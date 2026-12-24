"""Exercise request isolation and approval rules without CUDA or a real checkpoint."""

import copy
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from adapter_routes import LETTERS, SUITES, catalog, choose, identity, validate
from gemma_trial import ADAPTER, META, REVISION, SHA, sha
from incremental import DEFAULT, KEYS, approved
from resident_adapters import ResidentAdapters
from unified_chat import Chat

ACTIVE = "joint-003"
AUTO = {"mode": "auto"}
checks = dict.fromkeys(KEYS, True)


def adapter(folder, tag, **extra):
    folder.mkdir(parents=True)
    (folder / ADAPTER).write_bytes(tag.encode())
    (folder / "adapter_config.json").write_text("{}")
    meta = {
        "revision": REVISION,
        "baseSHA256": SHA,
        "adapterSHA256": sha(folder / ADAPTER),
        "adapterConfigSHA256": sha(folder / "adapter_config.json"),
        **extra,
    }
    (folder / META).write_text(json.dumps(meta))
    return meta


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.rec = self.root / "recovery" / "adapter-2"
        self.base = adapter(self.rec, "baseline")
        self.current = adapter(
            self.root / "versions" / ACTIVE,
            "approved",
            parent=self.base["adapterSHA256"],
            baseline=checks,
            checks=checks,
        )
        self.hash = self.current["adapterSHA256"]
        other = adapter(
            self.root / "versions" / "joint-004",
            "trial",
            parent=self.base["adapterSHA256"],
            baseline=checks,
            checks=checks,
        )
        self.versions = {ACTIVE: self.current, "joint-004": other}
        self.accepted = {ACTIVE: self.hash}
        totals = {k: [n - 3, n] for k, n in SUITES.items()}
        self.pair = {
            "members": [DEFAULT, ACTIVE],
            "firstPercent": 20,
            "method": "lora-cat-v1",
            "identities": [identity(self.base), identity(self.current)],
            "totals": totals.copy(),
            "checks": checks.copy(),
        }
        self.profiles = {
            "schema": 1,
            "profiles": {
                DEFAULT: {
                    "title": "Coding",
                    "identity": identity(self.base),
                    "scores": {"csharp": [5, 6], "java": [5, 6]},
                    "totals": totals,
                },
                ACTIVE: {
                    "title": "General",
                    "identity": identity(self.current),
                    "scores": {"csharp": [4, 6], "java": [5, 6]},
                    "totals": totals,
                },
            },
            "hybrids": [self.pair],
        }
        (self.root / "adapter-profiles.json").write_text(json.dumps(self.profiles))
        (self.root / "active.json").write_text(
            json.dumps({"accepted": self.accepted, "hash": self.hash, "name": ACTIVE})
        )

    def routes(self):
        return catalog(ACTIVE, self.base, self.versions, self.accepted, self.profiles)

    def chat(self):
        with patch("unified_chat.threading.Thread.start"):
            return Chat(self.root, self.root / "base", self.rec, self.root / "vision")


class RoutingTests(Fixture):
    def test_auto_scores_and_conservative_default(self):
        routes = self.routes()
        for topic, name in [
            ("csharp", DEFAULT),
            ("java", ACTIVE),
            ("reservoir", ACTIVE),
            ("followup", DEFAULT),
        ]:
            letter = next(k for k, v in LETTERS.items() if v == topic)
            actual = choose(
                AUTO,
                routes,
                "Do this",
                previous=DEFAULT,
                classify=Mock(return_value=letter),
            )
            self.assertEqual(actual["model"], name)
        self.assertEqual(
            choose(AUTO, routes, classify=lambda _: "../../other")["model"], ACTIVE
        )
        self.profiles["profiles"][DEFAULT]["scores"]["csharp"] = [6, 8]
        self.assertEqual(self.routes()["topics"]["csharp"], ACTIVE)

    def test_tied_leaders_keep_default_and_empty_classification_is_safe(self):
        third = "joint-004"
        meta = self.versions[third]
        self.accepted[third] = meta["adapterSHA256"]
        profile = copy.deepcopy(self.profiles["profiles"][DEFAULT])
        self.profiles["profiles"][third] = {**profile, "identity": identity(meta)}
        routes = self.routes()
        self.assertEqual(routes["topics"]["csharp"], ACTIVE)
        self.assertTrue(all(not item["leads"] for item in routes["items"].values()))
        self.assertEqual(choose(AUTO, routes, classify=lambda _: "")["model"], ACTIVE)
        self.assertEqual(
            choose(AUTO, routes, classify=lambda _: "A.")["topic"], "csharp"
        )

    def test_manual_never_calls_classifier_and_refuses_unapproved_ids(self):
        classify = Mock()
        self.assertEqual(
            choose(None, self.routes(), classify=classify)["model"], ACTIVE
        )
        self.assertEqual(
            choose({"mode": "force", "id": DEFAULT}, self.routes(), classify=classify)[
                "model"
            ],
            DEFAULT,
        )
        classify.assert_not_called()
        for selection in [
            {"mode": "force", "id": "joint-004"},
            {"mode": "force", "id": "../evil"},
            {"mode": "hybrid", "id": "joint-004"},
            {"mode": "auto", "path": "/anything"},
            {"mode": "legacy"},
            [],
            {"mode": "force", "id": []},
            {"mode": "auto", "id": ACTIVE},
        ]:
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                validate(selection, self.routes())

    def test_auto_and_explicit_hybrid_require_verified_pair(self):
        r = self.routes()
        selection = {"mode": "hybrid", "id": r["hybrids"][0]["id"]}
        decision = choose(selection, r)
        self.assertEqual(decision["members"], [DEFAULT, ACTIVE])
        self.assertEqual(decision["firstPercent"], 20)
        letter = next(k for k, v in LETTERS.items() if v == "mixed")
        self.assertEqual(
            choose(AUTO, r, classify=lambda _: letter)["model"], decision["model"]
        )
        for invalid in [
            {"firstPercent": 0},
            {"checks": dict(checks, math=False)},
            {"totals": dict(self.pair["totals"], programs=[1, 12])},
            {"identities": []},
            {"members": [DEFAULT, DEFAULT]},
            {"method": "merge"},
            {"totals": {}},
            {"firstPercent": True},
        ]:
            self.profiles["hybrids"] = [{**self.pair, **invalid}]
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                choose(selection, self.routes())
            self.assertEqual(
                choose(AUTO, self.routes(), classify=lambda _: letter)["model"], ACTIVE
            )

    def test_untrusted_profiles_and_regressed_versions_excluded(self):
        self.profiles["profiles"][DEFAULT]["identity"] = ["wrong", "config"]
        self.assertFalse(self.routes()["hybrids"])
        self.assertEqual(self.routes()["topics"]["csharp"], ACTIVE)
        self.accepted["joint-004"] = self.versions["joint-004"]["adapterSHA256"]
        self.versions["joint-004"]["checks"] = dict(checks, repair=False)
        self.assertFalse(self.routes()["items"]["joint-004"]["approved"])
        self.assertFalse(
            approved(
                {**self.current, "petroleumEvaluation": {}}, self.base["adapterSHA256"]
            )
        )

    def test_petroleum_requires_all_subjects_and_preserves_prior_gates(self):
        def rows(*subjects):
            return {
                k: {"recovery": 4, "before": 4, "after": 4, "total": 6}
                for k in subjects
            }

        candidate = dict(
            self.current,
            petroleumEvaluation=rows("drilling", "production", "reservoir"),
            engineeringEvaluation=rows(
                "petroleum", "chemical", "electrical", "software"
            ),
            softwareEvaluation=rows("questions", "traces", "programs"),
        )
        recovery = self.base["adapterSHA256"]
        self.assertTrue(approved(candidate, recovery))
        for section in ("engineeringEvaluation", "softwareEvaluation"):
            invalid = copy.deepcopy(candidate)
            del invalid[section]
            self.assertFalse(approved(invalid, recovery))
        for section, key in [
            ("engineeringEvaluation", "chemical"),
            ("softwareEvaluation", "questions"),
            ("petroleumEvaluation", "reservoir"),
        ]:
            invalid = copy.deepcopy(candidate)
            invalid[section][key]["after"] = 3
            self.assertFalse(approved(invalid, recovery))
        candidate["petroleumEvaluation"]["production"]["recovery"] = 5
        self.assertFalse(approved(candidate, recovery))
        del candidate["petroleumEvaluation"]["production"]
        self.assertFalse(approved(candidate, recovery))

    def test_chat_records_route_and_keeps_default_and_teacher(self):
        chat = self.chat()
        before = chat.setting.read_bytes()
        with patch.object(chat, "launch") as launch:
            res = chat.handle("send", {"question": "C# collections", "routing": AUTO})
        with (
            patch.object(chat, "ensure_model"),
            patch.object(chat, "generate", side_effect=["A", "Use a list"]) as gen,
        ):
            chat.work(**launch.call_args.kwargs)
        m = chat.handle("state", res)["messages"][0]
        self.assertEqual(m["model"], DEFAULT)
        self.assertEqual(m["answer"], "Use a list")
        self.assertEqual(m["routing"]["topic"], "csharp")
        self.assertEqual(gen.call_args.kwargs["refs"][0]["name"], DEFAULT)
        self.assertEqual(chat.setting.read_bytes(), before)
        self.assertEqual(chat.active, ACTIVE)
        self.assertFalse(chat.busy)
        with self.assertRaises(ValueError):
            chat.handle(
                "send",
                {"question": "no", "routing": {"mode": "force", "id": "joint-004"}},
            )
        with closing(chat.connect()) as db:
            self.assertEqual(
                db.execute("select count(*) from examples").fetchone()[0], 1
            )

    def test_modified_files_fail_before_generation(self):
        chat = self.chat()
        (self.rec / ADAPTER).write_bytes(b"changed")
        with patch.object(chat, "generate") as send, self.assertRaises(ValueError):
            chat.routed_answer(
                [{"question": "x"}], {"mode": "force", "id": DEFAULT}, "x"
            )
        send.assert_not_called()

    def test_hot_activation_persists_only_after_worker_confirmation(self):
        chat = self.chat()
        chat.proc = Mock()
        chat.proc.poll.return_value = None
        chat.pending_hash = self.base["adapterSHA256"]
        with (
            patch.object(chat, "spawn") as spawn,
            patch.object(chat, "request", side_effect=RuntimeError("rejected")),
        ):
            chat.work(activating=DEFAULT)
            self.assertEqual(chat.active, ACTIVE)
            self.assertEqual(json.loads(chat.setting.read_text())["name"], ACTIVE)
            spawn.assert_not_called()
        chat.pending_hash = self.base["adapterSHA256"]
        with (
            patch.object(chat, "spawn") as spawn,
            patch.object(
                chat,
                "request",
                return_value={"ready": True, "identity": identity(self.base)},
            ),
        ):
            chat.work(activating=DEFAULT)
            self.assertEqual(chat.active, DEFAULT)
            spawn.assert_not_called()

    def test_agent_jobs_use_selection_without_mutating_saved_default(self):
        chat = self.chat()
        with patch.object(chat, "launch"):
            chat.handle(
                "agent",
                {
                    "question": "/agent parallel\nreviewer: Inspect code\ndocs: Write docs",
                    "routing": {"mode": "force", "id": DEFAULT},
                },
            )
        with (
            patch.object(chat, "ensure_model"),
            patch.object(chat, "generate", return_value="ok"),
        ):
            chat.work(batch=chat.batch)
        self.assertTrue(all(j["routing"]["model"] == DEFAULT for j in chat.batch.jobs))
        self.assertEqual(chat.active, ACTIVE)


class CacheTests(Fixture):
    def setUp(self):
        super().setUp()
        model = Mock()
        model.peft_config = {"default": True}

        def select(slot, inference_mode):
            self.assertTrue(inference_mode)
            model.active_adapter = slot

        model.set_adapter.side_effect = select
        model.load_adapter.return_value = SimpleNamespace(
            missing_keys=[], unexpected_keys=[]
        )
        self.cache = ResidentAdapters(model, self.root, identity(self.current))
        self.ref = {"name": DEFAULT, "identity": identity(self.base)}
        self.other = {"name": ACTIVE, "identity": identity(self.current)}

    def test_load_once_restore_and_reuse(self):
        cache = self.cache
        for _ in range(3):
            with cache.use([self.ref]):
                self.assertNotEqual(cache.model.active_adapter, "default")
            self.assertEqual(cache.model.active_adapter, "default")
        cache.model.load_adapter.assert_called_once()
        with self.assertRaises(RuntimeError), cache.use([self.ref]):
            raise RuntimeError("generation failed")
        self.assertEqual(cache.model.active_adapter, "default")
        cache.activate(self.ref)
        with cache.use([self.other]):
            self.assertEqual(cache.model.active_adapter, "default")
        self.assertEqual(cache.model.active_adapter, cache.saved)

    def test_weighted_pair_never_changes_base(self):
        cache = self.cache
        for _ in range(2):
            with cache.use([self.ref, self.other], 20):
                self.assertNotEqual(cache.saved, cache.model.active_adapter)
        method = cache.model.base_model.add_weighted_adapter
        method.assert_called_once()
        self.assertEqual(method.call_args.args[1], [0.2, 0.8])
        self.assertEqual(method.call_args.kwargs["combination_type"], "cat")
        self.assertEqual(cache.model.active_adapter, "default")
        self.assertEqual(cache.count, 3)

    def test_failed_load_restores_previous(self):
        bad = copy.deepcopy(self.ref)
        bad["identity"][0] = "stale"
        with self.assertRaises(ValueError), self.cache.use([bad]):
            self.fail()
        self.cache.model.load_adapter.side_effect = RuntimeError("bad LoRA")
        with self.assertRaises(RuntimeError), self.cache.use([self.ref]):
            self.fail()
        self.assertEqual(self.cache.model.active_adapter, "default")
        self.assertEqual(self.cache.count, 1)
