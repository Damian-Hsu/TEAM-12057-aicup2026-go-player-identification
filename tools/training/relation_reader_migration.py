"""Revalidate frozen relation inputs after equivalent indexed-reader edits."""
import ast
import hashlib

from .. import PROJECT_ROOT
from ..features.index import file_sha256


_INDEX = 'tools/features/index.py'
_READER = 'tools/features/extract.py'
_CURRENT = {
    _INDEX: '1d7e937a3ebdf7ef4e2e5a935607549aa9be07c3f7dd19e6cf6504a9f3b8740a',
    _READER: '7d12215485b8591e2b5a1ae723288232e85d6bc9753606798ab95d2846211c2d',
}
_CURRENT_ROUTING = {
    'tools/features/official_raw.py': '3c30e77c1999620f82f338e3ef914fc0cbf0e81ebde645534163187ab226e434',
    'tools/features/recipes.py': 'e71295d76dd9c9510704247c0b2bb2701ba29d5efaef81fe5f2a09a50cc414c3',
}
_PREVIOUS_INDEX = 'ca7788d43cf036e57536455dffadace1e494b9961621c2083f3a8a7c4e3408c7'
_PREVIOUS_READER = {
    'relation_auxiliary': 'c41068fb3f511a7dcd63eb9d91ff0640e201274688a828f38b1c0bb15273e3b0',
    'relation_main': '5d9d2477b26c67772588537ebc16aed3dd9b3bc9b9394c716670c3ade06b186e',
}
_PREVIOUS_FITTER = '0dd0daa61d4bdbefb3c2762032ac6a9b9e0e3cb43b7a6c65032146cefbc6c3ff'
_FIT_AST = 'c7a5e770898f2d0f92560b3abf50e758690af881d3e19ad9e2cca88b2284a580'


def same_reader_pins(name, recorded, current, *, root=PROJECT_ROOT):
    """Compare all pins, allowing the audited reader edits for historical relation recipes.

    Index and auxiliary Reader edits affect docstrings. The main model's Reader
    also gained official raw namespaces and supplemental policy blocks. Relation
    reads historical raw recipes with an explicit global/played block list, so
    neither official handling nor the supplemental reader enters its path.
    """
    if recorded == current:
        return True
    previous = {_INDEX: _PREVIOUS_INDEX, _READER: _PREVIOUS_READER[name]}
    reviewed = {(path, sha, _CURRENT[path]) for path, sha in previous.items()}
    return recorded.keys() == current.keys() and all(
        sha == current[path] or (path, sha, current[path]) in reviewed
        for path, sha in recorded.items()
    ) and all(
        file_sha256(root/path) == sha for path, sha in _CURRENT_ROUTING.items()
    )


def same_normalizer_fit(recorded, path):
    """Match the prior fitter only when the current producer AST is unchanged."""
    tree = ast.parse(path.read_bytes())
    first_audit = next(i for i, node in enumerate(tree.body)
                       if isinstance(node, ast.FunctionDef) and node.name == 'audit_inputs')
    tree.body = tree.body[:first_audit]
    return recorded == _PREVIOUS_FITTER and hashlib.sha256(ast.dump(tree).encode()).hexdigest() == _FIT_AST
