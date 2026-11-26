"""``DoloresMeta`` / ``GhostMeta`` — the ghost's declared identity.

Answers: what must a ghost meta carry before the runtime may build anything from it.
"""

import json

import yaml

from ghoshell_container import Container
from ghoshell_moss.core.blueprint.ghost import Ghost, GhostMeta

from ._support import _dolores_meta

class TestDoloresMeta:
    def test_defaults(self):
        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleusMeta
        from ghoshell_moss.ghosts.dolores.emanation.nucleus import EmanationNucleusMeta

        meta = _dolores_meta()
        assert meta.name() == "dolores"
        assert meta.prototype() == "Dolores"
        # Dolores 默认挂载 ego 自醒 nucleus + emanation 信号适配 nucleus.
        metas = meta.nuclei_metas()
        assert len(metas) == 2
        assert isinstance(metas[0], DoloresEgoNucleusMeta)
        assert isinstance(metas[1], EmanationNucleusMeta)

    def test_nuclei_metas_fully_replaced_when_passed(self):
        """显式传 nuclei_metas 时完全替换默认, 不叠加."""
        from ghoshell_moss.core.blueprint.mindflow import NucleusMeta
        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleusMeta

        custom = DoloresEgoNucleusMeta()
        meta = _dolores_meta(nuclei_metas=[custom])
        assert meta.nuclei_metas() == [custom]

    def test_is_ghost_meta_abc(self):
        assert isinstance(_dolores_meta(), GhostMeta)

    def test_version_constant(self):
        assert isinstance(_dolores_meta().VERSION, str)
        assert _dolores_meta().VERSION

    def test_stubs_dir_contains_ground(self):
        stubs = _dolores_meta().stubs_dir()
        assert stubs.is_dir()
        assert (stubs / "GROUND.md").exists()

    def test_factory_returns_dolores(self, tmp_path):
        import logging
        from types import SimpleNamespace

        from ghoshell_moss.core.blueprint.host import MossSystemPrompter
        from ghoshell_moss.core.blueprint.matrix import Matrix
        from ghoshell_moss.core.concepts.shell import MOSShell
        from ghoshell_moss.core.session.mock_session import MockSession
        from ghoshell_moss.ghosts.dolores._runtime import Dolores

        from ._support import _MockMatrix, _MockPrompter

        container = Container()
        matrix = _MockMatrix(
            home=tmp_path, session=MockSession(), container=container,
            logger=logging.getLogger("dolores-test"),
        )
        container.set(Matrix, matrix)
        container.set(MOSShell, SimpleNamespace())
        container.set(MossSystemPrompter, _MockPrompter())

        meta = _dolores_meta()
        ghost = meta.factory(container)
        assert isinstance(ghost, Dolores)
        assert isinstance(ghost, Ghost)
        assert ghost.meta is meta
        assert ghost._home == tmp_path
        assert ghost._matrix is matrix
        assert ghost._dsh_launcher is None

    def test_dsh_plugin_bundle_is_a_package(self):
        bundle = _dolores_meta().dsh_plugin_bundle()
        assert bundle.is_dir()
        manifest = json.loads((bundle / "package.json").read_text(encoding="utf-8"))
        assert manifest["dsh"]["bundle"]["patch"] == "./cordis.patch.yml"
        assert (bundle / "index.ts").is_file()
        # the patch must mount the package the manifest declares -- one fact, two files.
        patch = yaml.safe_load((bundle / "cordis.patch.yml").read_text(encoding="utf-8"))
        assert patch[0]["insert"][0]["name"] == manifest["name"]
