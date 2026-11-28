import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { LMStudioClient } from "@lmstudio/sdk";

const model = "ornith-1.5-35b-a3b-magicquant";
const marker = "<|im_start|>assistant\n<think>\n";
const chat = [
    { role: "system", content: "Native template verification." },
    { role: "user", content: "First turn: π.\n  Retain whitespace." },
    { role: "assistant", content: "Earlier answer." },
    { role: "user", content: "Last turn." },
];
const digest = value => createHash("sha256").update(value, "utf8").digest("hex");
const identityKeys = ["identifier", "instanceReference", "modelKey", "path", "sizeBytes", "format", "deviceIdentifier"];

function idle(lms) {
    try {
        const rows = JSON.parse(execFileSync(lms, ["ps", "--json"], {
            timeout: 5000, encoding: "utf8", windowsHide: true, stdio: ["ignore", "pipe", "ignore"],
        })).filter(row => row.identifier === model);
        return rows.length === 1 && rows[0].status === "idle" && rows[0].queued === 0;
    } catch {
        return false;
    }
}

const [mode, slotMarker, lms] = process.argv.slice(2);
if (mode !== "--run" || !slotMarker || !lms || !idle(lms)) process.exit(75);

const deadline = setTimeout(() => {
    console.error("LM Studio render-only probe timed out.");
    process.exit(1);
}, 20000);
let warning = false;
const warn = () => { warning = true; };
const client = new LMStudioClient({
    baseUrl: "ws://127.0.0.1:1234", logger: { info() {}, debug() {}, warn, error: warn },
});
try {
    const matches = (await client.llm.listLoaded()).filter(handle => handle.identifier === model);
    if (matches.length !== 1) throw Error();
    const handle = matches[0];
    const before = await handle.getModelInfo();
    const capacity = await handle.getContextLength();
    if (before.deviceIdentifier !== null || before.format !== "gguf"
        || before.instanceReference !== handle.instanceReference || before.contextLength !== capacity
        || !Number.isSafeInteger(capacity) || capacity <= 0) throw Error();

    const rendered = await handle.applyPromptTemplate(chat, { omitBosToken: false, omitEosToken: false });
    const ids = await handle.tokenize(rendered);
    const after = await handle.getModelInfo();
    if (warning || !rendered.endsWith(marker) || !chat.every(message => rendered.includes(message.content))
        || !Array.isArray(ids) || !ids.length || !ids.every(id => Number.isSafeInteger(id) && id >= 0)
        || !identityKeys.every(key => before[key] === after[key])
        || after.contextLength !== capacity) throw Error();
    if (!idle(lms)) process.exitCode = 75;
    else console.log(JSON.stringify({
        capacity, promptSha256: digest(rendered), renderBytes: Buffer.byteLength(rendered),
        marker, nativeTokens: ids.length, tokenIdsSha256: digest(JSON.stringify(ids)),
    }));
} catch {
    console.error("LM Studio render-only probe failed.");
    process.exitCode = 1;
} finally {
    await client[Symbol.asyncDispose]();
    clearTimeout(deadline);
}
