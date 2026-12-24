"""The eleven MCP resources, through a real client.

An agent reads a resource instead of guessing what a complete document looks
like, so the nine examples must be the repository's own ``examples/*.json``
— shipped inside the package because the repository directory never reaches
an installed wheel — and the schema must be the one the CLI's
``export-schema`` prints. The modeling guide is the one resource that is
prose; what it must say is checked in ``test_server_metadata.py``. The drift
guard below holds the two copies of each example byte-for-byte equal; without
it the packaged copy could quietly fall behind the file the README links to.
"""

import json
from pathlib import Path

import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError
from typer.testing import CliRunner

from annealbridge.interfaces import bundled_examples
from annealbridge.interfaces.cli.main import app
from annealbridge.interfaces.mcp import mcp, server
from annealbridge.models import OptimizationProblem
from tests.conftest import EXAMPLES_DIR

pytestmark = pytest.mark.anyio

EXAMPLE_NAMES = (
    "knapsack",
    "integer_knapsack",
    "assignment",
    "tsp",
    "shift_scheduling",
    "exam_timetabling",
    "factory_scheduling",
    "tsp_template",
    "shift_scheduling_week",
)
EXAMPLE_URIS = tuple(f"annealbridge://examples/{name}" for name in EXAMPLE_NAMES)
JSON_URIS = EXAMPLE_URIS + ("annealbridge://schema",)
ALL_URIS = JSON_URIS + ("annealbridge://guide",)

# The directory the resources read from, inside the installed package: a
# plain data directory of ``annealbridge.interfaces``, outside the ``mcp``
# subpackage so a core-only install can read it too.
PACKAGED_EXAMPLES = Path(bundled_examples.__file__).parent / "examples"

runner = CliRunner()


async def _read(uri: str):
    async with Client(mcp) as client:
        result = await client.read_resource(uri)

    assert len(result.contents) == 1
    return result.contents[0]


async def test_the_eleven_resources_are_listed_with_their_metadata():
    async with Client(mcp) as client:
        listed = (await client.list_resources()).resources

    assert {str(resource.uri) for resource in listed} == set(ALL_URIS)
    assert len(listed) == 11
    for resource in listed:
        assert resource.mime_type == (
            "application/json" if str(resource.uri) in JSON_URIS else "text/plain"
        )
        assert resource.name
        assert resource.title
        assert resource.description


async def test_example_resources_carry_the_registry_metadata():
    # One source for name, title and description: the registry the CLI's
    # ``example`` command lists from.
    async with Client(mcp) as client:
        listed = {
            str(resource.uri): resource
            for resource in (await client.list_resources()).resources
        }

    assert bundled_examples.example_names() == EXAMPLE_NAMES
    for entry in bundled_examples.EXAMPLES:
        resource = listed[f"annealbridge://examples/{entry.name}"]
        assert resource.name == entry.name
        assert resource.title == entry.title
        assert resource.description == entry.description


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
async def test_an_example_resource_is_the_shipped_file_verbatim(name):
    content = await _read(f"annealbridge://examples/{name}")

    assert content.mime_type == "application/json"
    # The file's bytes decoded, not read_text(): universal newlines would
    # hide a CRLF copy that the resource then serves.
    assert content.text == (EXAMPLES_DIR / f"{name}.json").read_bytes().decode("utf-8")

    payload = json.loads(content.text)
    problem = OptimizationProblem.model_validate(payload)
    assert problem.name == payload["name"]


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_the_packaged_example_has_not_drifted_from_the_repository_one(name):
    assert (PACKAGED_EXAMPLES / f"{name}.json").read_bytes() == (
        EXAMPLES_DIR / f"{name}.json"
    ).read_bytes()


def test_the_package_ships_exactly_the_nine_examples():
    assert sorted(path.name for path in PACKAGED_EXAMPLES.glob("*.json")) == sorted(
        f"{name}.json" for name in EXAMPLE_NAMES
    )


def test_the_old_mcp_examples_directory_is_gone():
    mcp_package = Path(bundled_examples.__file__).parent / "mcp"
    assert not (mcp_package / "examples").exists()


async def test_the_schema_resource_is_what_export_schema_prints():
    content = await _read("annealbridge://schema")
    schema = OptimizationProblem.model_json_schema()

    assert content.mime_type == "application/json"
    assert json.loads(content.text) == schema
    # Same text, not merely the same object: the CLI's indentation too.
    assert content.text == json.dumps(schema, indent=2)

    exported = runner.invoke(app, ["export-schema"])
    assert exported.exit_code == 0
    assert json.loads(exported.output) == schema


async def test_the_guide_resource_ends_on_a_complete_document():
    content = await _read("annealbridge://guide")

    assert content.mime_type == "text/plain"
    assert content.text == server.MODELING_GUIDE
    # An agent copies this document, so it is parsed from what was served.
    document = json.loads(content.text[content.text.index("\n{\n") :])
    assert document == server.EXAMPLE_PROBLEM
    assert OptimizationProblem.model_validate(document).name == "knapsack"


async def test_an_unknown_resource_uri_is_refused():
    async with Client(mcp) as client:
        with pytest.raises(MCPError):
            await client.read_resource("annealbridge://examples/nope")
