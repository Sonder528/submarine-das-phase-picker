"""Rebuild typeset tables from paired counts and verify the archived summaries."""
import argparse
import csv
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
ARMS = ("Adapted backbone", "Time alignment", "Interval peaks", "Alignment + interval peaks")
MODELS = ("CNN", "ALIGNED", "CNN_EPISODE_APEX", "EPISODE_APEX")
P, S, WEAK, ALL, F1, U, FULL = (
    "weak_P_R10", "weak_S_R10", "weak_R10", "overall_R50", "known_F1_R50", "known_unmatched", "all_F1_R50")
FEATURES = (P, S, WEAK, ALL, F1, U)
END = r" \\"

def rows(name):
    with (DATA/name).open(newline="") as source:
        return list(csv.DictReader(source))

def fmt(key,value):
    return f"{value:,.0f}" if key == U else f"{100*value:.2f}"

def typeset(text):
    """Use the manuscript's thin space for groups in five- and six-digit counts."""
    return re.sub(r"(\d{2,3}),(\d{3})\b", r"\1\\,\2", text)


def table(path, columns, header, values):
    parts = [r"\begin{tabular}{" + columns + "}", r"\toprule",
             " & ".join(header) + END, r"\midrule"]
    for row in values:
        parts.append(r"\addlinespace[4pt]" if row is None else " & ".join(row) + END)
    path.write_text(typeset("\n".join(parts + [r"\bottomrule",r"\end{tabular}",""])))

def verify(recordings, result):
    cols=result["columns"]; by_scope=defaultdict(lambda: np.zeros(len(cols),dtype=np.int64))
    seen=set();sources=set();rec_ids=set()
    for r in recordings:
        seed,model,rec=int(r["seed"]),r["method"],r["record"]
        key=(seed,model,rec)
        assert key not in seen
        seen.add(key); sources.add(r["source"]);rec_ids.add(rec)
        counts=np.array([int(r[k]) for k in cols])
        for scope in ("all",r["cable"]):
            by_scope[scope,seed,model]+=counts
    assert (len(rec_ids),len(sources),len(seen))==(72,44,72*4*3)
    for scope, values in result["scope"].items():
        for i,seed in enumerate(result["seeds"]):
            for j,model in enumerate(MODELS):
                summed=by_scope[scope,seed,model]
                np.testing.assert_array_equal(summed, values["counts"][i][j])
                x=dict(zip(cols,summed))
                tp=x["tp50"];n=x["gt"]
                expected={P:x["weak_P_hit"]/x["weak_P_gt"], S:x["weak_S_hit"]/x["weak_S_gt"],
                          WEAK:x["weak_hit"]/x["weak_gt"], ALL:tp/n, U:x["known_unmatched"],
                          F1:2*tp/(n+tp+x[U]),FULL:2*tp/(n+tp+x["all_unmatched"]),
                          "all_unmatched":x["all_unmatched"], "prefix":x["prefix"]}
                np.testing.assert_allclose([expected[k] for k in result["metrics"]],
                                           values["rates"][i][j],rtol=1e-13,atol=1e-14)
    design={r["record_identifier"]:(r["source_id"],r["split"]) for r in rows("recordings.csv")}
    assert all(design[r["record"]]==(r["source"],"dev") for r in recordings)
    assert len({v[0] for v in design.values()})==384
    assert len(design)==600
    for source in set(v[0] for v in design.values()):
        assert len({split for s,split in design.values() if s==source})==1


HIST_MODELS = ("deepsub_scratch","deepsub_imagenet","scratch","pretrained","standard_tf","adapted","same_time","aligned","dual")
HIST_LABELS = ("DeepSubDAS, from scratch","DeepSubDAS, ImageNet","PhaseNet-DAS, from scratch","Published backbone","Standard Transformer","Adapted backbone","Same-time attention","Time alignment","Full model, interval peaks")
COMPARE = ("ALIGNED vs CNN","CNN_EPISODE_APEX vs CNN","EPISODE_APEX vs ALIGNED","EPISODE_APEX vs CNN_EPISODE_APEX","EPISODE_APEX vs CNN")
COMPARISON_LABELS = ("Alignment vs backbone","Interval peaks vs backbone","Both vs alignment","Both vs interval peaks","Both vs backbone")
DESIGN = {
    "CNN": ("Adapted backbone", "Off", "Off"),
    "ALIGNED": ("Alignment only", "On", "Off"),
    "CNN_EPISODE_APEX": ("Interval peaks only", "Off", "On"),
    "EPISODE_APEX": ("Both operations", "On", "On"),
}
NAMES = ("Backbone","Alignment","Interval peaks","Both")


def bold(value, best):
    return r"\textbf{" + value + "}" if best else value


def metric_rows(values, columns):
    """Mark ties at the displayed precision. U is a count to minimize."""
    formatted = [[f"{v:,.0f}" if k == U else f"{100*v:.2f}" for k,v in zip(columns,row)] for row in values]
    numbers = np.array([[float(v.replace(",","")) for v in row] for row in formatted])
    best = [numbers[:,j].min() if k==U else numbers[:,j].max() for j,k in enumerate(columns)]
    return [[bold(v,numbers[i,j]==best[j]) for j,v in enumerate(row)] for i,row in enumerate(formatted)]


def write_tex(path, lines):
    path.write_text(typeset("\n".join(lines)+"\n"))


def build(source, supplement):
    from historical import recall_summary, reporting_summary
    source.mkdir(parents=True,exist_ok=True)
    supplement.mkdir(parents=True,exist_ok=True)
    result=json.loads((DATA/"factorial_development.json").read_text())
    assert tuple(result["arms"]) == MODELS
    from paired_uncertainty import verify_intervals
    recordings=rows("development_record_counts.csv")
    verify(recordings,result)
    verify_intervals(recordings,result)
    keys=result["metrics"]
    cols=(WEAK,P,S,ALL,F1,U)
    def means(scope, metrics):
        return np.array(result["scope"][scope]["rates"]).mean(axis=0)[:,[keys.index(k) for k in metrics]]
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccrrrrrr@{}}",r"\toprule",
             r" & \multicolumn{2}{c}{Operations enabled} & \multicolumn{3}{c}{Weak recall, $\pm0.1$ s (\%)} & \multicolumn{3}{c@{}}{All phases, $\pm0.5$ s}"+END,
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-9}",
             r"Configuration & \shortstack{E2 time\\alignment} & \shortstack{Interval peak\\selection} & P + S & P & S & \shortstack[r]{Recall\\(\%)} & \shortstack[r]{Labelled F1\\(\%)} & \shortstack[r]{Unmatched\\reports}"+END,r"\midrule"]
    for model, values in zip(MODELS, metric_rows(means("all", cols), cols), strict=True):
        lines.append(" & ".join([*DESIGN[model], *values]) + END)
    write_tex(source/"tab_development.tex",lines+[r"\bottomrule",r"\end{tabular*}"])
    historic=list(recall_summary())
    for row,check in zip(historic,rows("historical_summary.csv"),strict=True):
        assert (row["group"],row["tolerance_s"]) == (check["group"],float(check["tolerance_s"]))
        for k in (*HIST_MODELS,"adapted_hits","aligned_hits","dual_hits","difference_pp","low_pp","high_pp","readout_pp","readout_low_pp","readout_high_pp"):
            np.testing.assert_allclose(row[k],float(check[k]),atol=1e-10,rtol=1e-11)
    from common_summary import MODELS as encoders, LABELS, load_rows, summarize
    shared=summarize(load_rows(DATA/"shared_readout_counts.csv"),load_rows(DATA/"recordings.csv"))
    archived=json.loads((DATA/"shared_readout_summary.json").read_text())
    for m in encoders:
        for ro in ("local","interval","interval_minus_local"):
            for metric,v in shared["models"][m][ro].items():
                np.testing.assert_allclose(v,archived["models"][m][ro][metric],rtol=1e-11,atol=1e-10)
    for comparator, metrics in shared["full_minus_comparator_under_interval"].items():
        for metric, triple in metrics.items():
            reference = archived["full_minus_comparator_under_interval"][comparator][metric]
            np.testing.assert_allclose(triple, reference, rtol=1e-11, atol=1e-10)
    combined = shared["complete_minus_adapted_local"]
    for key, expected in (("labelled_F1", [1.89, 1.13, 2.78]), ("weak_P_R10", [0.42, -1.36, 2.12])):
        np.testing.assert_array_equal(np.round(combined[key], 2), expected)
    (source / "paired_summary.json").write_text(json.dumps(shared, indent=2, allow_nan=False) + "\n")
    print("Verified paired interval-rule contrasts and the comparison with the local-maxima backbone.")
    historical_models=shared["models"]
    hd=[r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{10}{r}@{}}",r"\toprule",
        r" & \multicolumn{8}{c}{Recall (\%) by group and tolerance (s)} & \multicolumn{2}{c@{}}{Labelled, $\pm0.5$ s}"+END,
        r"\cmidrule(lr){2-9}\cmidrule(l){10-11}",
        r" & \multicolumn{2}{c}{All phases} & \multicolumn{2}{c}{Weak P + S} & \multicolumn{2}{c}{Weak P} & \multicolumn{2}{c}{Weak S} & &"+END,
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        "Model"+(r" & 0.1 & 0.5"*4)+r" & F1 (\%) & Unmatched"+END,r"\midrule"]
    histmetrics=("all_R10","all_R50","weak_R10","weak_R50","weak_P_R10","weak_P_R50","weak_S_R10","weak_S_R50","labelled_F1","labelled_unmatched")
    def display(m,key,readout):
        decimals=0 if key=="labelled_unmatched" else 2
        order=min if key=="labelled_unmatched" else max
        value=historical_models[m][readout][key]
        best=order(round(historical_models[id_][readout][key],decimals) for id_ in encoders)
        return bold(f"{value:,.{decimals}f}",round(value,decimals)==best)
    for j,code in enumerate(encoders):
        if j in (0,3):
            heading=r"Common local training protocol\textsuperscript{a}" if j==0 else r"Published PhaseNet-DAS weights\textsuperscript{b}"
            if j:hd.append(r"\addlinespace[3pt]")
            hd.append(r"\multicolumn{11}{@{}l}{\itshape "+heading+"}"+END)
        hd.append(" & ".join([LABELS[code],*[display(code,k,"interval") for k in histmetrics]])+END)
    hd.extend([r"\bottomrule",r"\end{tabular*}"])
    write_tex(source/"tab_historical.tex",hd)
    p_index=result["columns"].index("weak_P_gt")
    n=[result["scope"][c]["counts"][0][0][p_index] for c in ("KKFLS","TERRA")]
    write_tex(supplement/"weak_cable_counts.tex",[f"{n[0]:,} on KKFLS and {n[1]:,} on TERRA%"])
    def interval(item):
        m,lo,hi=[100*v for v in (item["mean"],*item["ci95"])]
        return f"${m:+.3f}$ (${lo:+.3f}$, ${hi:+.3f}$)"
    contrasts=[]
    for label,k in zip(COMPARISON_LABELS,COMPARE):
        v=result["contrasts"][k]
        contrasts.append([label]+[interval(v[m]) for m in (WEAK,F1,"marked_reduction")])
    table(supplement/"tab_contrasts.tex","@{}lrrr@{}",["Comparison","Weak recall (pp)","Labelled F1 (pp)","Unmatched reduction (\\%)"],contrasts)
    cable_rows=[]
    wider=cols+(FULL,)
    for scope in ("KKFLS","TERRA"):
        if cable_rows:cable_rows.append(None)
        for i,v in enumerate(metric_rows(means(scope,wider),wider)):
            cable_rows.append([scope if i==0 else "",NAMES[i],*v])
    head=["Weak P+S","Weak P","Weak S","All","Labelled F1","Unmatched","Full F1"]
    table(supplement/"tab_cables.tex","@{}llrrrrrrr@{}",["Cable","Picker"]+head,cable_rows)
    controls=rows("development_means.csv")
    cnames=(("CNN","Backbone"),("SAME_TIME","Same-time attention"),("LOCAL_DEFORMABLE_2D","Two-dimensional sampling"),("ALIGNED","Temporal sampling"))
    x=[[float(next(r for r in controls if r["scope"]=="ALL" and r["model"]==k)[m]) for m in wider] for k,name in cnames]
    table(supplement/"tab_controls.tex","@{}lrrrrrrr@{}",["E2 features"]+head,[[name,*vals] for (_,name),vals in zip(cnames,metric_rows(x,wider))])
    def delta_ci(r,point,low,high):
        if point=="readout_pp":
            def signed(x):
                return f"{x:+.3f}" if round(x,3)!=0 else "0.000"
            return f"${signed(r[point])}$ (${signed(r[low])}$, ${signed(r[high])}$)"
        return f"${r[point]:+.2f}$ (${r[low]:+.2f}$, ${r[high]:+.2f}$)"
    histrows=[[str(r["group"]),f"{r['tolerance_s']:.1f}",f"{r['references']:,}",f"{r['adapted_hits']:,}",f"{r['aligned_hits']:,}",f"{r['dual_hits']:,}",
               delta_ci(r,"difference_pp","low_pp","high_pp"),delta_ci(r,"readout_pp","readout_low_pp","readout_high_pp")] for r in historic]
    table(supplement/"tab_history_ci.tex","@{}lrrrrrrr@{}",["Group","s","References","Adapted","Aligned","Final","Sampling (pp)","Interval rule (pp)"],histrows)
    fields=("weak_P_R10","labelled_F1","labelled_unmatched","full_F1")
    paired=[r"\begin{tabular}{@{}l*{8}{r}@{}}",r"\toprule",
            r" & \multicolumn{2}{c}{Weak P recall (\%)} & \multicolumn{2}{c}{Labelled F1 (\%)} & \multicolumn{2}{c}{Unmatched} & \multicolumn{2}{c@{}}{Full F1 (\%)}"+END,
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
            "Model configuration"+(" & Local & Interval"*4)+END,r"\midrule"]
    for m in encoders:
        if m == "adapted":
            paired.append(r"\midrule")
        name=LABELS[m]
        paired.append(" & ".join([name,*[display(m,k,r) for k in fields for r in ("local","interval")]])+END)
    write_tex(supplement/"tab_burden.tex",paired+[r"\bottomrule",r"\end{tabular}"])
    print("Verified 864 development rows, 3,192 historical fit/readout/record counts, all 64 common-readout recalls, and both F1 measures.")


if __name__=="__main__":
    command=argparse.ArgumentParser()
    command.add_argument("--source",type=Path,required=True)
    command.add_argument("--supplement",type=Path,required=True)
    args=command.parse_args()
    build(args.source,args.supplement)
