"""Optional independent native ORE multi-leg economic netting comparator.

Runs two fresh native cases from the same explicit synthetic source setup:
original local swaps versus one multi-leg Swap with ALL original LegData.
No native ORE dependency for the ordinary INGOT compression entrypoint.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
from xml.etree import ElementTree as ET


def parameter(root, node, name, value=None):
    chosen = root.find(f"{node}/Parameter[@name='{name}']")
    if chosen is None:
        raise ValueError(f"missing explicit source parameter {node}/{name}")
    if value is not None:
        chosen.text = value
    return chosen.text.strip()


def stage(source, workspace, case, net, currency, samples, aggregate):
    examples = workspace / ("multileg" if aggregate else "original") / "Examples"
    shutil.copytree(source / "Input", examples / "Input")
    root = examples / case
    shutil.copytree(source / case / "Input", root / "Input")
    ore = root / "Input" / "ore.xml"
    config = ET.parse(ore)
    portfolio = root / "Input" / parameter(config.getroot(),"./Setup","portfolioFile")
    book = ET.parse(portfolio)
    original = list(book.getroot())
    selected = [trade for trade in original if trade.findtext("TradeType")=="Swap"
                and trade.findtext("Envelope/NettingSetId")==net
                and len(trade.findall("SwapData/LegData"))>=2
                and {leg.findtext("Currency") for leg in trade.findall("SwapData/LegData")}=={currency}]
    if len(selected)<2 or len({trade.findtext("Envelope/CounterParty") for trade in selected})!=1:
        raise ValueError("select at least two explicitly local swaps sharing one legal net/counterparty")
    if any(any(node.tag!="LegData" for node in trade.find("SwapData")) for trade in selected):
        raise ValueError("multi-leg comparator requires pure source swap LegData")
    book.getroot().clear()
    if aggregate:
        combined = deepcopy(selected[0]); combined.set("id","multileg-economic-validation")
        swap_data = combined.find("SwapData")
        for leg in list(swap_data):
            swap_data.remove(leg)
        for trade in selected:
            for leg in trade.findall("SwapData/LegData"):
                swap_data.append(deepcopy(leg))
        book.getroot().append(combined)
    else:
        book.getroot().extend(selected)
    book.write(portfolio,encoding="utf-8",xml_declaration=True)
    sim = root / "Input" / parameter(config.getroot(),"./Analytics/Analytic[@type='simulation']","simulationConfigFile")
    settings = ET.parse(sim)
    counts=list(settings.getroot().iter("Samples"))
    if len(counts)!=1:
        raise ValueError("require one source Monte Carlo path count")
    counts[0].text=str(samples)
    settings.write(sim,encoding="utf-8",xml_declaration=True)
    config.write(ore,encoding="utf-8",xml_declaration=True)
    return root, [t.get("id") for t in selected], portfolio.resolve().relative_to(examples.resolve()).as_posix()


def run(executable, root):
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS","TBB_NUM_THREADS"):
        env[key]="1"
    start=perf_counter()
    completed=subprocess.run([str(executable),"Input/ore.xml"],cwd=root,env=env,
                             capture_output=True,text=True,timeout=300,check=False)
    elapsed=perf_counter()-start
    (root/"native.stdout.txt").write_text(completed.stdout)
    (root/"native.stderr.txt").write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"native ORE exit {completed.returncode}: {completed.stderr[-2000:]} "
                           f"{completed.stdout[-2000:]}")
    return elapsed


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))



def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def input_hashes(root):
    """Capture both case and shared inputs, not any native report output."""
    examples = root.parent
    return {path.relative_to(examples).as_posix(): file_digest(path)
            for folder in (examples / "Input", root / "Input")
            for path in sorted(folder.rglob("*")) if path.is_file()}


def verify_input_pair(left, right, portfolio):
    if not left or left.keys() != right.keys() or portfolio not in left:
        raise ValueError("native staged input keys differ or omit the portfolio")
    differences = tuple(sorted(key for key in left if left[key] != right[key]))
    if differences != (portfolio,):
        raise ValueError(f"native staged inputs must differ only in the selected portfolio: {differences}")
    return differences


def finite_number(value, field):
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"native report contains nonfinite {field}")
    return number


def native_npv_sum(rows):
    if not rows:
        raise ValueError("native NPV report is empty")
    total = sum(finite_number(row["NPV(Base)"], "NPV(Base)") for row in rows)
    if not isfinite(total):
        raise ValueError("native NPV sum is nonfinite")
    return total

def numeric_error(left, right, keys, fields, *, tol):
    l={tuple(row[key] for key in keys):row for row in left}
    r={tuple(row[key] for key in keys):row for row in right}
    if len(l)!=len(left) or len(r)!=len(right) or not l or l.keys()!=r.keys():
        raise ValueError("native report key sets differ, are empty, or have duplicates")
    errors={}
    for field in fields:
        pairs = tuple((finite_number(l[key][field], field), finite_number(r[key][field], field))
                      for key in l)
        errors[field]=max(abs(a-b) for a,b in pairs)
        scale=max(1.,max(abs(a) for a,_ in pairs))
        if errors[field]>max(tol,5e-7*scale):
            raise AssertionError(f"{field} economics differ: {errors[field]}, scale {scale}")
    return dict(rows=len(l),max_absolute_errors=errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True,help="synthetic Examples directory")
    parser.add_argument("--case",required=True,help="source case directory")
    parser.add_argument("--netting-set",required=True)
    parser.add_argument("--currency",required=True)
    parser.add_argument("--ore",type=Path,required=True)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--samples",type=int,default=32)
    args=parser.parse_args()
    args.workspace.mkdir(parents=True,exist_ok=False)
    base,ids,portfolio=stage(args.source,args.workspace,args.case,args.netting_set,args.currency,args.samples,False)
    merged,same,merged_portfolio=stage(args.source,args.workspace,args.case,args.netting_set,args.currency,args.samples,True)
    if ids != same or portfolio != merged_portfolio:
        raise ValueError("native source selection differs between staged cases")
    base_inputs, merged_inputs = input_hashes(base), input_hashes(merged)
    intentional_input_differences = verify_input_pair(base_inputs, merged_inputs, portfolio)
    executable = args.ore.resolve()
    executable_digest = file_digest(executable)
    baseline=run(executable,base)
    candidate=run(executable,merged)
    if (input_hashes(base) != base_inputs or input_hashes(merged) != merged_inputs
            or file_digest(executable) != executable_digest):
        raise ValueError("native executable or staged raw inputs changed during comparison")
    a,b=base/"Output",merged/"Output"
    net_path=f"exposure_nettingset_{args.netting_set}.csv"
    xva_rows=lambda root:[row for row in read(root/"xva.csv") if not row["#TradeId"] and row["NettingSetId"]==args.netting_set]
    base_npv = native_npv_sum(read(a/"npv.csv"))
    merged_npv = native_npv_sum(read(b/"npv.csv"))
    npv_delta=abs(base_npv-merged_npv)
    if npv_delta>max(.05,5e-7*abs(base_npv)):
        raise AssertionError(f"native NPV sum differs: {npv_delta}")
    profiles=numeric_error(read(a/net_path),read(b/net_path),("#NettingSet","Date"),("EPE","ENE","PFE"),tol=.05)
    adjustment=numeric_error(xva_rows(a),xva_rows(b),("NettingSetId",),("CVA","DVA"),tol=.05)
    raw_a,raw_b=read(a/"netcube.csv"),read(b/"netcube.csv")
    marks=numeric_error(raw_a,raw_b,("#Id","DateIndex","Sample","Depth"),("Value",),tol=.25)
    print(json.dumps(dict(source_ids=ids,source_swap_count=len(ids),multileg_swap_count=1,
        samples=args.samples,netting_set=args.netting_set,currency=args.currency,native_executable_sha256=executable_digest,
        original_input_sha256=base_inputs,multileg_input_sha256=merged_inputs,
        intentionally_different_inputs=intentional_input_differences,
        original_seconds=baseline,multileg_seconds=candidate,npv_absolute_difference=npv_delta,
        profiles=profiles,adjustment=adjustment,net_marks=marks,
        precision="native economic netting; per-trade float32 and report rounding differ"),indent=2))


if __name__=="__main__":
    main()
