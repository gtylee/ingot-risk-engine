"""Resolve an original source producer/consumer pair and verify its receipt."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_collateral_request import (
    require_legacy_mpor_source_layout, resolve_ore_symmetric_mpor_request,
)
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.collateral.ore_request_types import OreSymmetricMporRequest
from ingot.errors import UnsupportedInputError
from ingot.reports.publication import _file_digest, _identity, report_filename


@dataclass(frozen=True, slots=True)
class MporCliPair:
    producer: Path
    consumer: Path
    request: OreSymmetricMporRequest
    is_producer: bool


def _params(root, analytic):
    nodes=root.findall(f'./Analytics/Analytic[@type="{analytic}"]/Parameter')
    result={n.get('name'):(n.text or '').strip() for n in nodes}
    if len(result)!=len(nodes):
        raise ValueError(f'duplicate {analytic} parameters')
    return result


def _root(path):
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError('MPOR entrypoint must be a regular raw source file')
    return ET.parse(path).getroot()


def _candidate_pair(source: Path, candidate: Path, producer: bool):
    first,second=(source,candidate) if producer else (candidate,source)
    try:
        request=resolve_ore_symmetric_mpor_request(second,first)
    except (OSError,ValueError,ET.ParseError):
        return None
    return MporCliPair(first,second,request,producer)


def resolve_mpor_cli_pair(source: Path) -> MporCliPair:
    """Choose a uniquely source-bound sibling; never infer it from filenames."""
    source=Path(source)
    if source.is_symlink():raise UnsupportedInputError('MPOR entrypoint must not be a symlink')
    source=source.resolve();root=_root(source)
    if root.tag!='ORE':
        raise UnsupportedInputError('source MPOR entrypoint requires ORE XML')
    sim=_params(root,'simulation');xva=_params(root,'xva')
    if xva.get('active')!='Y' or xva.get('calculationType')!='Symmetric':
        raise UnsupportedInputError('source MPOR entrypoint must select Symmetric XVA')
    producer=sim.get('active')=='Y'
    if (producer and sim.get('storeFlows')!='Y') or (not producer and sim.get('active')!='N'):
        raise UnsupportedInputError('source MPOR entrypoint must select producer stored flows or inactive consumer simulation')
    require_legacy_mpor_source_layout(source,root)
    matches=[]
    for candidate in sorted(source.parent.glob('*.xml')):
        if candidate==source or candidate.is_symlink() or not candidate.is_file():continue
        try:
            other=_root(candidate)
            if other.tag!='ORE' or _params(other,'simulation').get('active')!=('N' if producer else 'Y'):
                continue
        except (OSError,ValueError,ET.ParseError):
            continue
        pair=_candidate_pair(source,candidate,producer)
        if pair is not None:matches.append(pair)
    if producer:
        # A producer owns the simulation cube and scenario data. Several
        # consumers may point at those same artifacts; select one supported
        # policy only as a validation context, not as producer lineage.
        supported = [pair for pair in matches
                     if _params(_root(pair.consumer), 'xva').get('exerciseNextBreak', 'N') == 'N']
        if not supported:
            raise UnsupportedInputError('MPOR producer requires a compatible consumer policy for source validation')
        return supported[0]
    if len(matches)!=1:
        raise UnsupportedInputError(f'MPOR consumer requires one matching raw producer; found {len(matches)}')
    return matches[0]


def select_mpor_cli_capability(source: Path, root: ET.Element, *, paths: OreRunPaths | None = None) -> str | None:
    """Recognize only selected Symmetric predecessor routes, not general swaps."""
    xva=_params(root,'xva');sim=_params(root,'simulation')
    if xva.get('active')!='Y' or xva.get('calculationType')!='Symmetric':return None
    if sim.get('active')=='N' and xva.get('cubeFile','').startswith('../') and xva.get('scenarioFile','').startswith('../'):
        require_legacy_mpor_source_layout(source,root,paths=paths)
        return 'exposure_mpor_consumer'
    if sim.get('active')=='Y' and sim.get('storeFlows')=='Y':
        require_legacy_mpor_source_layout(source,root,paths=paths)
        try:
            if resolve_mpor_cli_pair(source).is_producer:return 'exposure_mpor_producer'
        except (OSError,ValueError,ET.ParseError):
            pass
    return None


def verify_mpor_predecessor_receipt(pair: MporCliPair, *, manifest_name: str) -> dict:
    """Read only the committed INGOT sibling receipt and hash its owned artifacts.

    Consumers refuse native/unowned files, stale sources, incomplete scenario
    artifacts, and edited bytes. The producer's unrelated partial report status
    (e.g. curves) is separate from its complete required simulation artifacts.
    """
    lineage=pair.request.source_lineage
    case=pair.producer.parent.parent.resolve()
    directory=case/lineage.producer_output_path
    if directory.resolve()!=directory or not directory.is_relative_to(case):
        raise UnsupportedInputError('MPOR predecessor output must stay in the source case directory')
    if not report_filename(manifest_name):raise UnsupportedInputError("invalid predecessor receipt filename")
    path=directory/manifest_name
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError('MPOR consumer requires the committed INGOT producer receipt; run the source producer first')
    before=_file_digest(path)
    if before is None:raise UnsupportedInputError('MPOR predecessor receipt is not stable')
    receipt=json.loads(path.read_text())
    if (not isinstance(receipt,dict) or receipt.get('schema')!='ingot-original-cli-report-manifest-v2'
            or receipt.get('generation_id')!=_identity(receipt)
            or receipt.get('capability')!='exposure_mpor_producer'
            or receipt.get('source_entrypoint_sha256')!=sha256(pair.producer.read_bytes()).hexdigest()
            or receipt.get('source_entrypoint')!=str(pair.producer)
            or not isinstance(receipt.get('report_sha256'),dict)):
        raise UnsupportedInputError('MPOR predecessor receipt does not match the selected raw producer')
    required=(lineage.producer_cube_file,lineage.producer_scenario_file)
    for name in required:
        digest=receipt['report_sha256'].get(name)
        if (not report_filename(name) or not isinstance(digest,str) or len(digest)!=64
                or name not in receipt.get('computed_report_files',[])
                or _file_digest(directory/name)!=digest):
            raise UnsupportedInputError('MPOR predecessor scenario/cube artifact differs from committed bytes')
    artifacts=receipt.get('artifacts',[])
    if not isinstance(artifacts,list) or any(not isinstance(a,dict) for a in artifacts):
        raise UnsupportedInputError('MPOR predecessor receipt has invalid artifact metadata')
    provenance=[a for a in artifacts if a.get('name')=='predecessor_source_identity']
    if (len(provenance)!=1 or provenance[0].get('status')!='COMPLETE'
            or set(provenance[0].get('output_files',[]))!=set(required)
            or _file_digest(path)!=before):
        raise UnsupportedInputError('MPOR predecessor receipt lacks matching complete source lineage')
    return {'receipt_sha256':before,'generation_id':receipt['generation_id'],
            'directory':directory,'required_hashes':{name:receipt['report_sha256'][name] for name in required},
            'lineage_sha256':provenance[0].get('lineage_sha256'),
            'source_sha256':provenance[0].get('source_sha256')}
