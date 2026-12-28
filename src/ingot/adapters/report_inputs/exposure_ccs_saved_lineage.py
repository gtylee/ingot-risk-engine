"""Associate saved CCS inputs with an original Ingot producer, when recorded."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from ingot.adapters.original_cli_publisher import (
    LEGACY_MANIFEST_SCHEMA, MANIFEST_FILENAME, MANIFEST_SCHEMA,
)
from ingot.errors import UnsupportedInputError
from ingot.reports.publication import read_generation_receipt

_PRODUCER_ROLES = ("scenario_cube", "aggregation_scenario_data")


def _receipt_digest(path: Path) -> str | None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise UnsupportedInputError("saved CCS generation receipt must be a regular file")
    return sha256(path.read_bytes()).hexdigest() if path.exists() else None


@dataclass(frozen=True, slots=True)
class SavedCcsLineage:
    receipt_path: Path
    receipt_digest: str | None
    producer_generation: str | None

    @property
    def metadata(self) -> dict[str, str]:
        if self.producer_generation is None:
            return {}
        return {"producer_generation_id": self.producer_generation}

    def assert_unchanged(self) -> None:
        if _receipt_digest(self.receipt_path) != self.receipt_digest:
            raise UnsupportedInputError("saved CCS generation receipt changed during aggregation")


def read_saved_ccs_lineage(output: Path, input_digests: dict[str, str]) -> SavedCcsLineage:
    path = output / MANIFEST_FILENAME
    before = _receipt_digest(path)
    receipt = read_generation_receipt(output, MANIFEST_FILENAME, MANIFEST_SCHEMA, LEGACY_MANIFEST_SCHEMA)
    generation = None
    if receipt is not None:
        artifacts = receipt.get("artifacts", ())
        if not isinstance(artifacts, (tuple, list)) or any(
                not isinstance(a, dict) or not isinstance(a.get("output_files", []), list)
                or not all(isinstance(name, str) for name in a.get("output_files", ()))
                for a in artifacts
        ):
            raise UnsupportedInputError("invalid saved CCS generation receipt artifacts")
        roles = {role: [a for a in artifacts if a.get("name") == role and a.get("analytic") == "simulation"]
                 for role in _PRODUCER_ROLES}
        claimed = [a for matches in roles.values() for a in matches if a.get("output_files")]
        owned_hashes = receipt["report_sha256"]
        # An unrelated generation can share an output directory. Only a role
        # claiming at least one selected input can assert their joint origin.
        if any(name in a["output_files"] for a in claimed for name in input_digests):
            if any(len(matches) != 1 for matches in roles.values()):
                raise UnsupportedInputError("saved CCS producer receipt must own both cube roles")
            entries = [roles[role][0] for role in _PRODUCER_ROLES]
            names = [name for a in entries for name in a.get("output_files", ())]
            if (any(a.get("status") != "COMPLETE" or len(a.get("output_files", ())) != 1 for a in entries)
                    or len(names) != 2 or set(names) != set(input_digests)
                    or {name: owned_hashes.get(name) for name in names} != input_digests):
                raise UnsupportedInputError("saved CCS cube pair differs from the Ingot producer receipt")
            generation = receipt["generation_id"]
        # Replay replaces the original publication receipt. Preserve its
        # producer link, rather than treating a prior native replay as proof.
        if receipt.get("capability") == "exposure_ccs_saved_xva":
            for artifact in artifacts:
                if "producer_generation_id" not in artifact:
                    continue
                original = artifact["producer_generation_id"]
                if (artifact.get("name") != "xva" or artifact.get("analytic") != "xva"
                        or generation is not None or not isinstance(original, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", original)
                        or artifact.get("input_sha256") != input_digests):
                    raise UnsupportedInputError("saved CCS cube pair differs from recorded Ingot lineage")
                generation = original
    result = SavedCcsLineage(path, before, generation)
    result.assert_unchanged()
    return result
