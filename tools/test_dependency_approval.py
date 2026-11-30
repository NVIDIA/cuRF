# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise dependency approval against real Git revisions and tracked inputs."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from check_dependencies import _check, _policy

_POLICY = "tools/dependency_approvals.toml"
_BASELINE = '[baseline]\nnative = ["cccl", "openssl"]\npypi = ["typing-extensions"]\n'
_HASH = "--hash=sha256:" + "a" * 64
_APPROVAL = """
[[approved]]
ecosystem = "pypi"
name = "new-package"
issue = 42
reason = "Needed by the documentation build."
"""


class DependencyApprovalTest(unittest.TestCase):
    """Create an isolated revision and check changes made to its working tree."""

    def setUp(self):
        """Commit a representative set of declarations."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.git("init", "-q")
        self.write(
            "CMakeLists.txt",
            "find_package(OpenSSL 3 REQUIRED)\nfind_package(CCCL 3.3.4 REQUIRED)\n",
        )
        self.write("docs/requirements.in", "Typing_Extensions>=4\n")
        self.write("docs/requirements.lock", f"typing-extensions==4.1 {_HASH}\n")
        self.write(_POLICY, _BASELINE)
        self.git(
            "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "Base"
        )
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        """Run Git in the fixture repository."""
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def write(self, path, content):
        """Write and stage a tracked fixture file."""
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
        self.git("add", "--", path)

    def check(self):
        """Return failures and the emitted change report."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            errors = _check(self.root, self.base)
        return errors, output.getvalue()

    def test_reports_changes_to_known_dependencies(self):
        """A version bump and file removal are visible without requiring approval."""
        self.write("docs/requirements.lock", f"typing-extensions==4.2 {_HASH}\n")
        self.write(
            "CMakeLists.txt",
            "# find_package(OpenSSL 3 REQUIRED)\nfind_package(CCCL 3.3.4 REQUIRED)\n",
        )
        errors, output = self.check()
        self.assertEqual(errors, [])
        self.assertIn(
            "Changed pypi:typing-extensions in docs/requirements.lock: ==4.1 -> ==4.2", output
        )
        self.assertIn("Removed native:openssl in CMakeLists.txt", output)

    def test_requires_approval_for_new_transitive_package(self):
        """A name found only in the lock still requires an issue."""
        self.write(
            "docs/requirements.lock",
            f"typing-extensions==4.1 {_HASH}\nNew_Package==1.0 \\\n    {_HASH}\n",
        )
        errors, output = self.check()
        self.assertIn("Added pypi:new-package in docs/requirements.lock", output)
        self.assertIn("Unapproved dependency pypi:new-package in docs/requirements.lock", errors[0])
        self.write(_POLICY, _BASELINE + _APPROVAL)
        errors, output = self.check()
        self.assertEqual(errors, [])
        self.assertIn("Approval for pypi:new-package cites issue #42", output)

    def test_rejects_baseline_growth(self):
        """Adding a name to the baseline cannot substitute for an approval."""
        self.write(
            _POLICY, _BASELINE.replace('"typing-extensions"', '"typing-extensions", "new-package"')
        )
        self.assertIn("Frozen baseline grew with pypi:new-package", self.check()[0][0])

    def test_bootstrap_uses_merge_base_inventory(self):
        """The first policy may grandfather only dependencies present at the merge base."""
        self.git("rm", "-q", _POLICY)
        self.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "No policy",
        )
        self.base = self.git("rev-parse", "HEAD").strip()
        self.write(_POLICY, _BASELINE)
        self.assertEqual(self.check()[0], [])
        self.write(_POLICY, _BASELINE.replace('"openssl"', '"openssl", "boost"'))
        self.assertIn("Frozen baseline grew with native:boost", self.check()[0][0])

    def test_bootstrap_recognizes_renamed_contract(self):
        """Keep dependencies declared only in the base revision's old manifest."""
        legacy = "cmake/processing/dependencies.json"
        contract = json.dumps({"schema": 1, "dlpack": {"version": "1.3"}})
        self.git("rm", "-q", _POLICY)
        self.write(legacy, contract)
        self.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "Legacy contract and no policy",
        )
        self.base = self.git("rev-parse", "HEAD").strip()
        self.git("rm", "-q", legacy)
        self.write("cmake/core/dependencies.json", contract)
        self.write(_POLICY, _BASELINE.replace('"cccl"', '"cccl", "dlpack"'))

        errors, output = self.check()
        self.assertEqual(errors, [])
        self.assertIn(f"Removed native:dlpack in {legacy}", output)

    def test_rejects_stale_docs_lock(self):
        """An existing pin must satisfy the edited direct requirement."""
        self.write("docs/requirements.in", "Typing_Extensions>=4.2\n")
        self.write(
            "docs/requirements.lock",
            f"typing-extensions==4.1 {_HASH}\n"
            f'typing-extensions==4.2 ; python_version < "3" {_HASH}\n',
        )
        self.assertEqual(
            self.check()[0],
            ["docs/requirements.lock does not pin a version satisfying Typing_Extensions>=4.2"],
        )

    def test_finds_multiline_cmake_package(self):
        """Literal declarations are tracked and commented-out declarations are ignored."""
        self.write(
            "cmake/More.cmake",
            "#[[\nfind_package(Fake REQUIRED)\n]]\n"
            'find_package (\n  "Boost" 1.85 REQUIRED\n)\n'
            "find_package(Foo${SUFFIX} REQUIRED)\n",
        )
        errors, output = self.check()
        self.assertEqual(len(errors), 1)
        self.assertIn("Unapproved dependency native:boost in cmake/More.cmake", errors[0])
        self.assertIn("Added native:boost in cmake/More.cmake", output)

    def test_rejects_diverging_native_pins(self):
        """The image and the SDK must use the same shared source pins."""
        self.write("container/sources.lock.tsv", "cccl\t3.3.4\tcommit\thash\turl\n")
        self.write(
            "cmake/core/dependencies.json",
            json.dumps(
                {
                    "schema": 1,
                    "cccl": {
                        "version": "3.3.5",
                        "commit": "commit",
                        "archive_url": "url",
                        "archive_sha256": "hash",
                    },
                }
            ),
        )
        errors, _ = self.check()
        self.assertIn(
            "Source pin for cccl differs between container/sources.lock.tsv "
            "and cmake/core/dependencies.json",
            errors,
        )

    def test_approves_native_names_with_underscores(self):
        """The approval file accepts the same names as the CMake inventory."""
        self.write("cmake/Extra.cmake", "find_package([=[nlohmann_json]=] 3.11 REQUIRED)\n")
        self.assertIn("Unapproved dependency native:nlohmann_json", self.check()[0][0])
        self.write(
            _POLICY,
            _BASELINE
            + _APPROVAL.replace('"pypi"', '"native"').replace('"new-package"', '"nlohmann_json"'),
        )
        errors, output = self.check()
        self.assertEqual(errors, [])
        self.assertIn("Reason: Needed by the documentation build.", output)

    def test_checks_requirements_options_and_includes(self):
        """Read tracked requirements under both affix styles and common pip options."""
        self.write(
            "container/test-requirements.in",
            "--only-binary=:all:\n--no-binary test-two\n-i https://example.invalid/simple\n"
            "--extra-index-url=https://example.invalid/extra\n"
            "--constraint=dev_requirements.txt\n-rrequirements.lock\n"
            "test-one==1.2 --no-binary=test-one\n"
            "-e git+https://example.invalid/dependency.git#egg=example-editable\n",
        )
        self.write("container/dev_requirements.txt", "test-two==1.2\n")
        self.write("container/requirements.lock", "test-three==1.2\n")
        errors, _ = self.check()
        for package in ("test-one", "test-two", "test-three", "example-editable"):
            self.assertTrue(any(f"Unapproved dependency pypi:{package} " in e for e in errors))

    def test_rejects_unscanned_include(self):
        """An include cannot bypass the inventory through a different filename."""
        self.write("requirements.txt", "-r other-deps.pip\n")
        self.write("other-deps.pip", "unapproved==1\n")
        with self.assertRaisesRegex(ValueError, "requirements.txt: .*tracked requirements file"):
            self.check()

    def test_retains_full_cmake_specs_and_ignores_embedded_commands(self):
        """Quoted and bracket arguments cannot create or swallow dependency calls."""
        self.write(
            "CMakeLists.txt",
            "set(X [=[ #[[ ]=])\n"
            'message(STATUS "Example:\nfind_package(Fake REQUIRED)\n")\n'
            'set(PIN "v3.0" CACHE STRING "revision") find_package(OpenSSL REQUIRED)\n'
            'FetchContent_Declare(CCCL URL "https://example.invalid/pkg(v1).tar.gz" '
            "GIT_TAG ${PIN} URL_HASH SHA256=abc)\n",
        )
        errors, output = self.check()
        self.assertEqual(errors, [])
        self.assertIn("Changed native:openssl in CMakeLists.txt", output)
        self.assertIn('pkg(v1).tar.gz" GIT_TAG v3.0 URL_HASH SHA256=abc', output)
        self.assertNotIn("native:fake", output)

    def test_inventories_python_project_metadata(self):
        """Include direct, optional, build and group requirements."""
        self.write(
            "pyproject.toml",
            '[project]\ndependencies = ["direct"]\n'
            '[project.optional-dependencies]\ntest = ["optional"]\n'
            '[build-system]\nrequires = ["build"]\n'
            '[dependency-groups]\nlint = ["group"]\n'
            'dev = [{include-group = "lint"}]\n',
        )
        errors, _ = self.check()
        self.assertEqual(len(errors), 4)
        for package in ("direct", "optional", "build", "group"):
            self.assertTrue(any(f"pypi:{package} in pyproject.toml" in error for error in errors))

    def test_checks_all_docs_pins_and_prereleases(self):
        """Reject unhashed or ranged transitive entries and unrequested prereleases."""
        self.write(
            "docs/requirements.lock",
            f"typing-extensions==4.3a1 {_HASH}\nnew-package>=1.0\n",
        )
        errors, _ = self.check()
        self.assertIn(
            "docs/requirements.lock needs an exact version and SHA-256 hash for new-package>=1.0",
            errors,
        )
        self.assertIn(
            "docs/requirements.lock does not pin a version satisfying Typing_Extensions>=4", errors
        )

    def test_checks_rapids_override(self):
        """List RAPIDS dependencies and compare shared object IDs with the source lock."""
        self.write("container/sources.lock.tsv", "CCCL\t3.3.4\tcurrent\thash\turl\n")
        self.write(
            "container/rapids-override.json",
            '{"packages": {"CCCL": {"version": "3.3.4", "git_tag": "old"}, "extra": {}}}',
        )
        errors, output = self.check()
        self.assertIn("Added native:extra in container/rapids-override.json", output)
        self.assertTrue(any("cccl differs" in e and "rapids-override.json" in e for e in errors))

    def test_rejects_missing_docs_input(self):
        """Require both sides of the docs lock check."""
        self.git("rm", "docs/requirements.in")
        self.assertIn(
            "docs/requirements.in and docs/requirements.lock must both be tracked", self.check()[0]
        )

    def test_rejects_malformed_policy(self):
        """Invalid approvals get a diagnostic that identifies the policy file."""
        for change in (
            _APPROVAL * 2,
            _APPROVAL.replace("issue = 42", "issue = true"),
            _APPROVAL.replace("issue = 42", "issue = 0"),
            _APPROVAL.replace('reason = "Needed by the documentation build."', "reason = 123"),
            _APPROVAL.replace('reason = "Needed by the documentation build."', ""),
            _APPROVAL.replace("new-package", "new_package"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, _POLICY):
                _policy(_BASELINE + change)

    def test_ignores_untracked_files(self):
        """Local files do not affect the CI inventory until staged."""
        (self.root / "requirements-local.txt").write_text("local-only==1\n", encoding="utf-8")
        self.assertEqual(self.check(), ([], ""))


if __name__ == "__main__":
    unittest.main()
