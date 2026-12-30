"""Bind ORE's launch and Setup paths at the request boundary."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET


def source_case_directory(ore_xml: Path) -> Path:
    """Default for path-only Python readers, not the process CLI."""
    entrypoint = Path(ore_xml).resolve()
    if entrypoint.parent.name.casefold() == "input":
        return entrypoint.parent.parent
    return entrypoint.parent


def _setup_directory(setup: ET.Element, name: str, default: str) -> Path:
    values = setup.findall(f"./Parameter[@name='{name}']")
    if len(values) > 1 or (values and (len(values[0]) or set(values[0].attrib) != {"name"})):
        raise ValueError(f"Setup {name} is ambiguous")
    return Path(((values[0].text or "").strip() or default) if values else default)


@dataclass(frozen=True, slots=True)
class OreRunPaths:
    """Resolved directory identities shared by one ORE request."""

    entrypoint: Path
    launch_dir: Path
    input_dir: Path
    output_dir: Path
    source_layout_differs: bool
    output_is_absolute: bool

    @classmethod
    def bind(
        cls, ore_xml: Path, root: ET.Element, *, working_directory: Path | None = None,
    ) -> OreRunPaths:
        source = Path(ore_xml).resolve()
        case = source_case_directory(source)
        launch_dir = case if working_directory is None else Path(working_directory).resolve()
        setups = root.findall("./Setup")
        if len(setups) != 1:
            raise ValueError("one ORE Setup block is required for path binding")
        input_ref = _setup_directory(setups[0], "inputPath", "Input")
        output_ref = _setup_directory(setups[0], "outputPath", "Output")
        input_dir = (launch_dir / input_ref).resolve()
        output_dir = (launch_dir / output_ref).resolve()
        # Determine whether a legacy reader would use the wrong paths. This
        # is a guard only; no source selection may fall back to this layout.
        source_layout_differs = (launch_dir != case and
                                 (not input_ref.is_absolute() or not output_ref.is_absolute()))
        return cls(source, launch_dir, input_dir, output_dir, source_layout_differs,
                   output_ref.is_absolute())

    def assert_entrypoint(self, ore_xml: Path) -> None:
        """A bound directory identity cannot be reused for a different entrypoint."""
        if self.entrypoint != Path(ore_xml).resolve():
            raise ValueError("ORE run paths belong to a different entrypoint")

    def publication_directory(self) -> Path:
        """Keep publication within the launch or explicit absolute case tree."""
        if not (self.output_dir.is_relative_to(self.launch_dir)
                or (self.output_is_absolute
                    and self.output_dir.is_relative_to(source_case_directory(self.entrypoint)))):
            raise ValueError("outputPath must stay within the ORE case directory")
        if (self.output_dir.is_relative_to(self.input_dir)
                or self.input_dir.is_relative_to(self.output_dir)
                or self.entrypoint.is_relative_to(self.output_dir)):
            raise ValueError("outputPath must be separate from raw Input and the ORE entrypoint")
        return self.output_dir


def assembly_run_paths(assembly) -> OreRunPaths:
    """Return the bound paths (or bind an older path-only assembly explicitly)."""
    paths = getattr(assembly, "run_paths", None)
    if paths is None:
        root = ET.parse(assembly.entrypoint).getroot()
        paths = OreRunPaths.bind(assembly.entrypoint, root)
    paths.assert_entrypoint(assembly.entrypoint)
    return paths
