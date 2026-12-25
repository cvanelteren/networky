"""The type stubs must describe the compiled module exactly."""

import ast
import doctest
import inspect
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

import networky
from networky import _networky as compiled

STUB = Path(networky.__file__).with_name("_networky.pyi")
TREE = ast.parse(STUB.read_text())
CLASSES = {node.name: node for node in TREE.body if isinstance(node, ast.ClassDef)}
FUNCTIONS = {node.name: node for node in TREE.body if isinstance(node, ast.FunctionDef)}


def signature(node):
    """Parameters of a stub function as (name, default) pairs."""
    spec = node.args
    positional = [a.arg for a in spec.args if a.arg not in ("self", "cls")]
    missing = [None] * (len(positional) - len(spec.defaults))
    defaults = missing + [ast.literal_eval(d) for d in spec.defaults]
    named = [ast.literal_eval(d) if d else None for d in spec.kw_defaults]
    keywords = [a.arg for a in spec.kwonlyargs]
    return list(zip(positional, defaults)), list(zip(keywords, named))


def runtime_signature(function):
    parameters = [
        p for p in inspect.signature(function).parameters.values() if p.name != "self"
    ]

    def pairs(keyword_only):
        return [
            (p.name, None if p.default is p.empty else p.default)
            for p in parameters
            if (p.kind is p.KEYWORD_ONLY) == keyword_only
        ]

    return pairs(False), pairs(True)


def test_stub_lists_every_name():
    public = {name for name in dir(compiled) if not name.startswith("_")}
    assert public == CLASSES.keys() | FUNCTIONS.keys()


@pytest.mark.parametrize("name", FUNCTIONS)
def test_function_stubs(name):
    function = getattr(compiled, name)
    assert signature(FUNCTIONS[name]) == runtime_signature(function)
    assert ast.get_docstring(FUNCTIONS[name]) == inspect.getdoc(function)


@pytest.mark.parametrize("name", CLASSES)
def test_class_stubs(name):
    cls = getattr(compiled, name)
    stubs = {
        node.name: node for node in CLASSES[name].body if isinstance(node, ast.FunctionDef)
    }
    public = {member for member in vars(cls) if not member.startswith("_")}
    assert public == {member for member in stubs if not member.startswith("_")}
    for member in public:
        found = inspect.getattr_static(cls, member)
        if not inspect.isdatadescriptor(found):
            assert signature(stubs[member]) == runtime_signature(getattr(cls, member))
    if "__new__" in stubs:
        assert signature(stubs["__new__"]) == runtime_signature(cls)


def test_exports_exist():
    modules = [networky, networky.generators, networky.hyper, networky.io, networky.layout]
    for module in modules:
        assert all(hasattr(module, name) for name in module.__all__)


def test_docstring_examples_and_version():
    assert doctest.testmod(networky).failed == 0
    try:
        installed = version("networky")
    except PackageNotFoundError:
        pytest.skip("running from a source tree")
    assert networky.__version__ == installed
