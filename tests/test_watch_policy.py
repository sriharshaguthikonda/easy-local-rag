"""Behavior tests for ``watch_policy.eligible``.

``eligible(relative: str)`` reports whether a portable relative path may be
watched. Eligible names are relative paths whose segments are not hidden,
not VCS/dependency/cache directories, not Office lock files, and whose
extension is one of the allowed document types. Unicode names are allowed.
The tests use no filesystem access and no external dependencies.
"""

import unittest

from watch_policy import eligible

ALLOWED_EXTENSIONS = (
    ".txt",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".xhtml",
    ".shtml",
    ".dhtml",
    ".docx",
)


class TestEligibleAcceptsAllowedNames(unittest.TestCase):
    def test_root_level_file_for_each_allowed_extension(self):
        for ext in ALLOWED_EXTENSIONS:
            with self.subTest(ext=ext):
                self.assertTrue(eligible("notes" + ext))

    def test_nested_file_for_each_allowed_extension(self):
        for ext in ALLOWED_EXTENSIONS:
            with self.subTest(ext=ext):
                self.assertTrue(eligible("docs/guides/notes" + ext))

    def test_deeply_nested_path(self):
        self.assertTrue(eligible("a/b/c/d/e/f/report.docx"))

    def test_extension_matching_is_case_insensitive(self):
        names = (
            "Notes.TXT",
            "NOTES.Md",
            "Guide.MARKDOWN",
            "Index.HTML",
            "Old.HTM",
            "Page.XHTML",
            "Portal.SHTML",
            "Frame.DHTML",
            "Report.DOCX",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(eligible(name))

    def test_unicode_names(self):
        names = (
            "отчёт.txt",
            "café.markdown",
            "документы/заметки.md",
            "日本語/設計書.txt",
            "报告/说明.markdown",
            "σελίδα.html",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(eligible(name))


class TestEligibleRejectsAbsolutePaths(unittest.TestCase):
    def test_posix_absolute_paths(self):
        names = ("/notes.txt", "/home/user/notes.md", "/tmp/docs/readme.txt")
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_windows_absolute_paths(self):
        names = (
            "C:\\notes.txt",
            "C:/notes.txt",
            "D:\\work\\docs\\report.docx",
            "\\\\server\\share\\notes.md",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


class TestEligibleRejectsTraversalPaths(unittest.TestCase):
    def test_leading_traversal(self):
        names = ("../notes.txt", "../../etc/passwd.txt", "../../../../secrets.md")
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_internal_traversal(self):
        names = ("docs/../notes.txt", "a/b/../../notes.md", "docs/sub/../../../x.txt")
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_backslash_traversal(self):
        for name in ("..\\notes.txt", "..\\..\\secret.txt"):
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


class TestEligibleRejectsHiddenParts(unittest.TestCase):
    def test_hidden_directories(self):
        names = (".notes/plan.txt", "docs/.secrets/plan.md", "a/.b/c/.d/report.docx")
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_hidden_files(self):
        names = (".plan.txt", "docs/.private.md", "notes/.hidden.markdown")
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


class TestEligibleRejectsSpecialDirectories(unittest.TestCase):
    def test_git_directory(self):
        names = (".git/config.txt", ".git/notes.md", "repo/.git/objects/pack.docx")
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_node_modules(self):
        names = (
            "node_modules/pkg/README.txt",
            "app/node_modules/lib/util.md",
            "frontend/src/node_modules/dep/index.html",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_pycache(self):
        names = (
            "__pycache__/notes.txt",
            "src/__pycache__/mod.md",
            "a/b/__pycache__/x.docx",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


class TestEligibleRejectsOfficeLockFiles(unittest.TestCase):
    def test_tilde_dollar_lock_files(self):
        names = (
            "~$report.docx",
            "docs/~$draft.docx",
            "~$notes.md",
            "plan/~$budget.markdown",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


class TestEligibleRejectsSensitiveFilenames(unittest.TestCase):
    def test_credentials_and_passwords_files(self):
        names = (
            "credentials.txt",
            "passwords.txt",
            "notes/credentials.txt",
            "docs/passwords.txt",
            "a/b/c/passwords.txt",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


class TestEligibleRejectsDisallowedExtensions(unittest.TestCase):
    def test_pdf_files(self):
        for name in ("report.pdf", "manual.PDF", "docs/spec.Pdf"):
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_code_files(self):
        names = (
            "script.py",
            "app.js",
            "main.ts",
            "run.sh",
            "tool.c",
            "App.java",
            "lib.rs",
            "src/main.go",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertFalse(eligible(name))

    def test_shortcut_files(self):
        for name in ("shortcut.lnk", "link.url", "Docs/Bookmark.LNK"):
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


class TestEligibleRejectsMalformedNames(unittest.TestCase):
    def test_empty_name(self):
        self.assertFalse(eligible(""))

    def test_name_without_extension(self):
        for name in ("README", "docs/notes"):
            with self.subTest(name=name):
                self.assertFalse(eligible(name))


if __name__ == "__main__":
    unittest.main()
