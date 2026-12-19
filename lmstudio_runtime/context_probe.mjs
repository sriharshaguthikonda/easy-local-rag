import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile, rm, writeFile } from "node:fs/promises";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import { nativeSession } from "./bridge.mjs";

const execute = promisify(execFile);
const pinnedModel = "ornith-1.5-35b-a3b-magicquant";
const marker = "<|im_start|>assistant\n<think>\n";
const baseline = [
    { role: "system", content: "Native template verification." },
    { role: "user", content: "First turn: π.\n  Retain whitespace." },
    { role: "assistant", content: "Earlier answer." },
    { role: "user", content: "Last turn." },
];
const probeSha256 = "71f05d690bb5d8bd610647ba89e0f968433e6548d7cc09c7429e263d053283f4";
const words = "cat dog fox sun sky red tan hat log pen bag cup map car bus jam fog cow pig ant bat owl ash sea".split(" ");
const keys = ["identifier", "modelKey", "path", "sizeBytes", "instanceReference", "deviceIdentifier", "format"];
// lease.sh supplies the marker used for cancellation recovery.
const [mode, slot, lms] = process.argv.slice(2);
// --metadata names one loaded model so enrolment can bind the reviewed deployment's model.
const requested = mode === "--metadata" ? process.env.EASY_RAG_LMSTUDIO_MODEL : undefined;
if (requested !== undefined && !/^[\w.-]{1,128}$/.test(requested)) throw Error("model");
const model = requested ?? pinnedModel;
const target = Number(process.env.EASY_RAG_PROBE_TARGET);
const seed = Number(process.env.EASY_RAG_PROBE_SEED ?? "0");
const maxTokens = target === 1 ? 1 : 1024;
const digest = value => createHash("sha256").update(value, "utf8").digest("hex");
let stage = "lease";
let session;
let timer;

async function idle() {
    const { stdout } = await execute(lms, ["ps", "--json"], { timeout: 5000, maxBuffer: 1024 * 1024, windowsHide: true });
    const rows = JSON.parse(stdout).filter(row => row.identifier === model);
    return rows.length === 1 && rows[0].status === "idle" && rows[0].queued === 0;
}

function fixture(size) {
    const nonces = [0, 1, 2].map(n => digest(`${target}:fixture:${n}${seed ? `:${seed}` : ""}`).slice(0, 10));
    let state = (target + 1 + seed) >>> 0;
    const filler = count => Array.from({ length: count }, () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return words[(state >>> 8) % words.length];
    }).join(" ");
    return {
        nonces,
        messages: [
            { role: "system", content: "This is a synthetic data extraction check. Respond with only the requested values in order, separated by spaces, without explanation." },
            { role: "user", content: [
                `BEGIN KEY: ${nonces[0]}`,
                filler(Math.floor(size / 2)),
                `MIDDLE KEY: ${nonces[1]}`,
                filler(Math.ceil(size / 2)),
                `END KEY: ${nonces[2]}`,
                "Output the three values for BEGIN KEY, MIDDLE KEY, END KEY in that order, separated by spaces. Never guess.",
            ].join("\n") },
        ],
    };
}

async function inspectLoaded() {
    const { LMStudioClient } = await import("@lmstudio/sdk");
    let warning = false;
    const warn = () => { warning = true; };
    const client = new LMStudioClient({
        baseUrl: "ws://127.0.0.1:1234", logger: { info() {}, debug() {}, warn, error: warn },
    });
    try {
        const matches = (await client.llm.listLoaded()).filter(handle => handle.identifier === model);
        if (matches.length !== 1) throw Error("model");
        const handle = matches[0];
        const info = await handle.getModelInfo();
        const context = await handle.getContextLength();
        const identity = Object.fromEntries(keys.map(key => [key, info[key]]));
        if (warning || identity.deviceIdentifier !== null || identity.format !== "gguf" ||
            info.instanceReference !== handle.instanceReference || info.contextLength !== context
            || !Number.isSafeInteger(context) || context <= 0) throw Error("model");
        return { identity, context };
    } finally {
        await client[Symbol.asyncDispose]();
    }
}

try {
    if (mode === "--metadata") {
        console.log(JSON.stringify(await inspectLoaded()));
    } else if (mode === "--recover") {
        const armed = JSON.parse(await readFile(slot, "utf8"));
        process.exitCode = armed.identifier === model && await idle() ? 0 : 75;
    } else {
        if (mode !== "--run" || !slot || !lms || !Number.isSafeInteger(seed) || seed < 0
            || !Number.isSafeInteger(target) || (target !== 1 && target < 256)) throw Error();
        if (!(await idle())) { process.exit(75); }
        timer = setTimeout(() => {
            console.error(JSON.stringify({ stage, target, error: "timeout" }));
            session?.abort();
            const cleanup = setTimeout(() => process.exit(1), 3500);
            cleanup.unref();
        }, Math.max(1, Math.ceil(target / 60000)) * 300000);
        stage = "metadata";
        const loaded = await execute(process.execPath, [fileURLToPath(import.meta.url), "--metadata"],
            { timeout: 15000, maxBuffer: 65536, windowsHide: true });
        const { identity, context } = JSON.parse(loaded.stdout);
        const instanceSha256 = digest(JSON.stringify(identity));
        if (target + maxTokens + 2 >= context) throw Error("count");
        session = await nativeSession({
            idle,
            arm: current => writeFile(slot, JSON.stringify(current), { flag: "wx" }),
            disarm: () => rm(slot),
        });
        stage = "inspect";
        await session.inspect({ identity, probe: baseline, probeSha256, generationMarker: marker,
            context, framingMax: 2, outputLimit: 1024, admitContext: context });
        stage = "prepare";
        let size = Math.max(0, target - 120);
        let data = fixture(size);
        let prepared = await session.prepare(data);
        for (let i = 0; i < 3 && target > 1 && prepared.nativeTokens !== target; i++) {
            size += target - prepared.nativeTokens;
            data = fixture(size);
            prepared = await session.prepare(data);
        }
        if (target > 1 && prepared.nativeTokens !== target) throw Error("count");
        console.log(JSON.stringify({ phase: "prepared", target, seed, instanceSha256, loadedContext: context, reserve: maxTokens,
            native: prepared.nativeTokens, bytes: Buffer.byteLength(prepared.rendered), sha256: prepared.promptSha256 }));
        stage = "predict";
        const started = performance.now();
        const result = await session.predict({ promptSha256: prepared.promptSha256, maxTokens, answerBytes: 4096 });
        const normalized = result.text.trim().toLowerCase();
        const found = data.nonces.map(nonce => normalized.includes(nonce));
        const allInOrder = found.every(Boolean) && data.nonces.every((nonce, index) =>
            index === 0 || normalized.indexOf(nonce) > normalized.indexOf(data.nonces[index - 1]));
        const delta = Number.isSafeInteger(result.promptTokens) ? result.promptTokens - prepared.nativeTokens : null;
        const expectedEnd = target === 1
            ? result.stopReason === "maxPredictedTokensReached" && result.outputTokens === 1
            : result.stopReason === "eosFound" && allInOrder;
        const pass = expectedEnd && delta !== null && delta >= 0 && delta <= 2
            && Number.isSafeInteger(result.outputTokens) && result.outputTokens > 0 && result.outputTokens <= maxTokens
            && (result.truncated === null || result.truncated === false);
        console.log(JSON.stringify({ phase: "complete", target, seed, pass, native: prepared.nativeTokens,
            prompt: result.promptTokens ?? null, output: result.outputTokens ?? null, reason: result.stopReason,
            delta, found, allInOrder,
            context: result.effectiveContext ?? null, echoedMax: result.maxTokens ?? null,
            echoedOverflow: result.overflow ?? null, truncation: result.truncated,
            seconds: Math.round((performance.now() - started) / 1000),
        }));
        if (!pass) process.exitCode = 1;
    }
} catch (error) {
    console.error(JSON.stringify({ stage, target, error: error.code ?? (["count", "model"].includes(error.message) ? error.message : error.name) }));
    process.exitCode = 1;
} finally {
    await session?.close();
    clearTimeout(timer);
}
