# -*- coding: utf-8 -*-
"""
rounds_lab.py — BUJINGANGA (LAB)
- Lê o datalake_megasena.xlsx
- Gera dashboard no terminal (e opcional .md)
- Roda backtest walk-forward (placar)
Tudo focado em análise/experimento com dados históricos.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from math import comb, log
from collections import Counter, defaultdict
import random

import pandas as pd


# =========================
# CONFIG PADRÃO
# =========================
DEFAULT_XLSX = "datalake_megasena.xlsx"

DEZENAS_COLS = ["d1", "d2", "d3", "d4", "d5", "d6"]

PRIMOS = set([2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59])

# bins
SUM_BIN = 10         # soma em faixas de 10
SPAN_BIN = 5         # amplitude (max-min) em faixas de 5

# Regras (mantém o "espírito" do seu rounds.py)
MAX_OVERLAP_WITH_LAST = 2
FORBID_SEQ3 = True
FORBID_ALL_IN_ONE_DECADE = True  # evita 6 números na mesma dezena (1-10 etc.)
MAX_IN_ONE_DECADE = 4            # limite relaxado; 5+ é raríssimo

# Amostragem
N_CANDIDATES_DEFAULT = 50_000    # para gerar 10 sugestões em um único treino (histórico)
N_CANDIDATES_BACKTEST = 6_000    # para backtest (para rodar em tempo razoável)
TOP_K = 10                       # "10 jogos" do experimento
ALPHA_SMOOTH = 0.8               # smoothing Laplace

ARTIFACT_DIR = "artifacts"


# =========================
# UTIL
# =========================
def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def norm_str(s) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return "LOCAL NÃO PREENCHIDO"
    s = str(s).strip()
    return s.upper() if s else "LOCAL NÃO PREENCHIDO"


# =========================
# LOAD + CLEAN
# =========================
def load_datalake(xlsx_path: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path)

    # tipos e ordenação
    df["concurso"] = df["concurso"].astype(int)
    df = df.sort_values("concurso").reset_index(drop=True)

    df["data_sorteio"] = pd.to_datetime(df["data_sorteio"], errors="coerce")

    # normalização de local/cidade/uf
    df["local_norm"] = df["local_sorteio"].apply(norm_str)
    df["cidade_norm"] = df["cidade_sorteio"].apply(norm_str)
    df["uf_norm"] = df["uf_sorteio"].apply(norm_str)

    # dezenas
    for c in DEZENAS_COLS:
        df[c] = df[c].astype(int)

    df["dezenas"] = df[DEZENAS_COLS].apply(lambda r: tuple(sorted(r.tolist())), axis=1)

    # flags úteis
    if "acumulado" in df.columns:
        df["acumulado_bool"] = df["acumulado"].astype(bool)
    else:
        # fallback
        df["acumulado_bool"] = df["ganhadores_sena"].astype(int).eq(0)

    # streak_before: quantos acumulados vinham antes deste concurso
    streak = 0
    streak_before = []
    for acc in df["acumulado_bool"].tolist():
        streak_before.append(streak)
        if acc:
            streak += 1
        else:
            streak = 0
    df["streak_before"] = streak_before

    return df


# =========================
# FEATURES (do seu datalake)
# =========================
@dataclass(frozen=True)
class Feat:
    odd: int
    sum_bin: int
    primes: int
    birthday: int
    max_consec: int
    decade_pattern: tuple
    max_in_decade: int
    distinct_last_digits: int
    mult10: int
    mult5: int
    span_bin: int

def decade_pattern(nums: tuple[int, ...]) -> tuple[int, ...]:
    # 1-10, 11-20, ..., 51-60
    bins = [(1,10),(11,20),(21,30),(31,40),(41,50),(51,60)]
    out = []
    for a,b in bins:
        out.append(sum(1 for x in nums if a <= x <= b))
    return tuple(out)

def max_consecutive_run(nums: tuple[int, ...]) -> int:
    # maior sequência consecutiva dentro do concurso
    best = 1
    run = 1
    for i in range(1, len(nums)):
        if nums[i] == nums[i-1] + 1:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best

def compute_feat(nums: tuple[int, ...]) -> Feat:
    odd = sum(1 for x in nums if x % 2 == 1)
    s = sum(nums)
    sum_bin_id = s // SUM_BIN
    primes = sum(1 for x in nums if x in PRIMOS)
    birthday = sum(1 for x in nums if x <= 31)
    max_consec = max_consecutive_run(nums)

    pat = decade_pattern(nums)
    max_in_dec = max(pat)

    last_digits = {x % 10 for x in nums}
    distinct_last = len(last_digits)

    mult10 = sum(1 for x in nums if x % 10 == 0)
    mult5 = sum(1 for x in nums if x % 5 == 0)

    span = max(nums) - min(nums)
    span_bin_id = span // SPAN_BIN

    return Feat(
        odd=odd,
        sum_bin=sum_bin_id,
        primes=primes,
        birthday=birthday,
        max_consec=max_consec,
        decade_pattern=pat,
        max_in_decade=max_in_dec,
        distinct_last_digits=distinct_last,
        mult10=mult10,
        mult5=mult5,
        span_bin=span_bin_id,
    )


# =========================
# DISTRIBUIÇÕES EMPÍRICAS (aprendizado por dados)
# =========================
def build_distributions(df_train: pd.DataFrame) -> dict[str, Counter]:
    d = {
        "odd": Counter(),
        "sum_bin": Counter(),
        "primes": Counter(),
        "birthday": Counter(),
        "max_consec": Counter(),
        "decade_pattern": Counter(),
        "max_in_decade": Counter(),
        "distinct_last_digits": Counter(),
        "mult10": Counter(),
        "mult5": Counter(),
        "span_bin": Counter(),
    }

    for nums in df_train["dezenas"].tolist():
        f = compute_feat(nums)
        d["odd"][f.odd] += 1
        d["sum_bin"][f.sum_bin] += 1
        d["primes"][f.primes] += 1
        d["birthday"][f.birthday] += 1
        d["max_consec"][f.max_consec] += 1
        d["decade_pattern"][f.decade_pattern] += 1
        d["max_in_decade"][f.max_in_decade] += 1
        d["distinct_last_digits"][f.distinct_last_digits] += 1
        d["mult10"][f.mult10] += 1
        d["mult5"][f.mult5] += 1
        d["span_bin"][f.span_bin] += 1

    return d

def logprob(value, counter: Counter, alpha: float = ALPHA_SMOOTH) -> float:
    # Laplace smoothing: (count + alpha) / (N + alpha*K)
    n = sum(counter.values())
    if n == 0:
        return 0.0
    k = max(len(counter), 1)
    p = (counter.get(value, 0) + alpha) / (n + alpha * k)
    return math.log(p)


# =========================
# REGRAS + SCORE (motor)
# =========================
@dataclass
class Weights:
    w_odd: float = 1.0
    w_sum: float = 0.9
    w_primes: float = 0.7
    w_bday: float = 0.6
    w_consec: float = 0.6
    w_decpat: float = 0.9
    w_lastdigits: float = 0.5
    w_mult10: float = 0.4
    w_mult5: float = 0.3
    w_span: float = 0.5
    w_ovlp_last: float = 0.6  # teoria simples

def overlap(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    return len(set(a) & set(b))

def violates_rules(nums: tuple[int, ...], last_nums: tuple[int, ...] | None) -> bool:
    if FORBID_ALL_IN_ONE_DECADE:
        if max(decade_pattern(nums)) == 6:
            return True
    if max(decade_pattern(nums)) > MAX_IN_ONE_DECADE:
        return True
    if FORBID_SEQ3 and max_consecutive_run(nums) >= 3:
        return True
    if last_nums is not None and overlap(nums, last_nums) > MAX_OVERLAP_WITH_LAST:
        return True
    return False

def score_candidate(
    nums: tuple[int, ...],
    dist: dict[str, Counter],
    w: Weights,
    last_nums: tuple[int, ...] | None,
) -> float:
    f = compute_feat(nums)

    # score empírico: o quão "típico" é no histórico (naive Bayes de features)
    s = 0.0
    s += w.w_odd       * logprob(f.odd, dist["odd"])
    s += w.w_sum       * logprob(f.sum_bin, dist["sum_bin"])
    s += w.w_primes    * logprob(f.primes, dist["primes"])
    s += w.w_bday      * logprob(f.birthday, dist["birthday"])
    s += w.w_consec    * logprob(f.max_consec, dist["max_consec"])
    s += w.w_decpat    * logprob(f.decade_pattern, dist["decade_pattern"])
    s += w.w_lastdigits* logprob(f.distinct_last_digits, dist["distinct_last_digits"])
    s += w.w_mult10    * logprob(f.mult10, dist["mult10"])
    s += w.w_mult5     * logprob(f.mult5, dist["mult5"])
    s += w.w_span      * logprob(f.span_bin, dist["span_bin"])

    # teoria simples: overlap com o último concurso (desencoraja repetir muito)
    if last_nums is not None:
        ov = overlap(nums, last_nums)
        # punição suave: mais overlap => score menor
        s += w.w_ovlp_last * (-0.6 * ov)

    return s


# =========================
# GERAR PORTFÓLIO (10 combos)
# =========================
def generate_portfolio(
    df_train: pd.DataFrame,
    n_candidates: int,
    top_k: int,
    weights: Weights,
    seed: int | None = None,
    diversify_max_overlap: int = 2,
) -> list[dict]:
    if seed is not None:
        random.seed(seed)

    dist = build_distributions(df_train)
    last_nums = df_train["dezenas"].iloc[-1] if len(df_train) else None

    # heap para manter top candidatos sem explodir memória
    heap = []  # (score, nums)
    seen = set()

    for _ in range(n_candidates):
        nums = tuple(sorted(random.sample(range(1, 61), 6)))
        if nums in seen:
            continue
        seen.add(nums)

        if violates_rules(nums, last_nums):
            continue

        sc = score_candidate(nums, dist, weights, last_nums)

        if len(heap) < 3000:
            heap.append((sc, nums))
        else:
            # mantém só os 3000 melhores para o filtro de diversidade final
            worst_idx = min(range(len(heap)), key=lambda i: heap[i][0])
            if sc > heap[worst_idx][0]:
                heap[worst_idx] = (sc, nums)

    heap.sort(reverse=True, key=lambda x: x[0])  # melhores primeiro

    # Seleção diversificada (portfólio)
    chosen = []
    for sc, nums in heap:
        if len(chosen) >= top_k:
            break
        if all(overlap(nums, c["nums"]) <= diversify_max_overlap for c in chosen):
            chosen.append({"score": sc, "nums": nums})

    # fallback: se não conseguiu 10 por restrições, completa sem diversidade
    if len(chosen) < top_k:
        for sc, nums in heap:
            if len(chosen) >= top_k:
                break
            if nums not in [c["nums"] for c in chosen]:
                chosen.append({"score": sc, "nums": nums})

    return chosen


# =========================
# DASHBOARD
# =========================
def dashboard(df: pd.DataFrame, out_md: str | None = None) -> None:
    lines = []

    def add(line=""):
        print(line)
        lines.append(line)

    add("="*78)
    add("BUJINGANGA — DASHBOARD DO DATALAKE (MEGA-SENA)  [modo laboratório]")
    add("="*78)

    add(f"Concursos: {len(df)} | {df['concurso'].min()} → {df['concurso'].max()}")
    dmin = df["data_sorteio"].min()
    dmax = df["data_sorteio"].max()
    add(f"Datas: {dmin.date() if pd.notna(dmin) else '??'} → {dmax.date() if pd.notna(dmax) else '??'}")

    add("")
    add("Qualidade do dado (faltantes):")
    for col in ["local_sorteio", "cidade_sorteio", "uf_sorteio", "valor_arrecadado", "data_proximo_concurso"]:
        miss = df[col].isna().sum() if col in df.columns else 0
        add(f"  - {col}: {miss}")

    add("")
    add("Top 10 cidades (sede do sorteio):")
    top_c = df["cidade_norm"].value_counts().head(10)
    for k, v in top_c.items():
        add(f"  - {k}: {v}")

    add("")
    add("Top locais (era/tipo):")
    top_l = df["local_norm"].value_counts().head(10)
    for k, v in top_l.items():
        add(f"  - {k}: {v}")

    # Distribuições rápidas
    add("")
    add("Distribuições (histórico inteiro):")
    feats = [compute_feat(x) for x in df["dezenas"].tolist()]
    odd_counts = Counter(f.odd for f in feats)
    add(f"  - ímpares (moda): {odd_counts.most_common(1)[0][0]} | {dict(sorted(odd_counts.items()))}")

    primes_counts = Counter(f.primes for f in feats)
    add(f"  - primos  (moda): {primes_counts.most_common(1)[0][0]} | {dict(sorted(primes_counts.items()))}")

    consec_counts = Counter(f.max_consec for f in feats)
    add(f"  - maior corrida consecutiva (moda): {consec_counts.most_common(1)[0][0]} | {dict(sorted(consec_counts.items()))}")

    add("")
    add("Dinâmica de acúmulo:")
    add(f"  - concursos acumulados: {int(df['acumulado_bool'].sum())} ({df['acumulado_bool'].mean()*100:.2f}%)")
    add("  - tamanhos de sequências de acumulados (top 10):")
    sizes = []
    s = 0
    for acc in df["acumulado_bool"].tolist():
        if acc:
            s += 1
        else:
            if s > 0:
                sizes.append(s)
            s = 0
    if s > 0:
        sizes.append(s)

    vc = Counter(sizes).most_common(10)
    add("    " + ", ".join([f"{k}x={v}" for k, v in vc]) if vc else "    (n/a)")

    if out_md:
        ensure_dir(os.path.dirname(out_md) or ".")
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"\n[ok] Dashboard salvo em: {out_md}")


# =========================
# BACKTEST (PLACAR)
# =========================
def theoretical_pmax_best_of_k(k=10) -> dict[int, float]:
    # distribuição teórica do melhor acerto entre k bilhetes aleatórios
    pk = {h: comb(6, h) * comb(60 - 6, 6 - h) / comb(60, 6) for h in range(7)}
    cdf = {}
    run = 0.0
    for h in range(7):
        run += pk[h]
        cdf[h] = run
    pmax = {}
    prev = 0.0
    for h in range(7):
        le = cdf[h] ** k
        pmax[h] = le - prev
        prev = le
    return pmax

def best_hits(preds: list[tuple[int, ...]], actual: tuple[int, ...]) -> int:
    aset = set(actual)
    return max(len(set(p) & aset) for p in preds)

def backtest(
    df: pd.DataFrame,
    start_idx: int,
    n_candidates: int,
    top_k: int,
    weights: Weights,
    seed: int = 123,
    out_csv: str | None = None,
) -> pd.DataFrame:
    random.seed(seed)

    rows = []
    pmax_theory = theoretical_pmax_best_of_k(k=top_k)

    for i in range(start_idx, len(df)):
        df_train = df.iloc[:i]
        target = df.iloc[i]
        actual = target["dezenas"]

        # “previsões” apenas como experimento histórico (train->target já conhecido)
        portfolio = generate_portfolio(
            df_train=df_train,
            n_candidates=n_candidates,
            top_k=top_k,
            weights=weights,
            seed=seed + i,
            diversify_max_overlap=2,
        )
        preds = [x["nums"] for x in portfolio]
        best = best_hits(preds, actual)

        # baseline: k bilhetes aleatórios
        baseline_preds = [tuple(sorted(random.sample(range(1, 61), 6))) for _ in range(top_k)]
        best_base = best_hits(baseline_preds, actual)

        rows.append({
            "concurso": int(target["concurso"]),
            "data": str(target["data_sorteio"].date()) if pd.notna(target["data_sorteio"]) else "",
            "best_hits_model": best,
            "best_hits_baseline": best_base,
        })

    res = pd.DataFrame(rows)

    if out_csv:
        ensure_dir(os.path.dirname(out_csv) or ".")
        res.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"[ok] Backtest salvo em: {out_csv}")

    # resumo
    print("\n" + "="*78)
    print("PLACAR — resumo do backtest (histórico)")
    print("="*78)
    def pct(s): return (s.value_counts(normalize=True).sort_index()*100).round(2)

    print("\nDistribuição do MELHOR acerto (seus 10):")
    print(pct(res["best_hits_model"]).to_string())

    print("\nDistribuição do MELHOR acerto (baseline aleatório 10):")
    print(pct(res["best_hits_baseline"]).to_string())

    print("\nBaseline teórico (10 aleatórios, calibragem):")
    print({k: round(v*100, 4) for k, v in pmax_theory.items()})

    print("\nGanho simples (média best_hits):")
    print(f"  modelo:   {res['best_hits_model'].mean():.3f}")
    print(f"  baseline: {res['best_hits_baseline'].mean():.3f}")
    print("="*78)

    return res


# =========================
# CLI
# =========================
def parse_args():
    p = argparse.ArgumentParser(description="Bujinganga (LAB) — dashboard + placar usando Excel")
    p.add_argument("--xlsx", default=DEFAULT_XLSX, help="Caminho do datalake Excel (xlsx)")
    p.add_argument("--dashboard", action="store_true", help="Mostra dashboard no terminal")
    p.add_argument("--save_md", action="store_true", help="Salva dashboard em artifacts/*.md")
    p.add_argument("--backtest", action="store_true", help="Roda backtest walk-forward (placar)")
    p.add_argument("--start_idx", type=int, default=200, help="A partir de qual índice iniciar o backtest")
    p.add_argument("--n_candidates", type=int, default=N_CANDIDATES_BACKTEST, help="Quantos candidatos por rodada no backtest")
    p.add_argument("--seed", type=int, default=123, help="Seed do laboratório")
    # pesos (para você brincar depois)
    p.add_argument("--w_odd", type=float, default=1.0)
    p.add_argument("--w_sum", type=float, default=0.9)
    p.add_argument("--w_primes", type=float, default=0.7)
    p.add_argument("--w_bday", type=float, default=0.6)
    p.add_argument("--w_consec", type=float, default=0.6)
    p.add_argument("--w_decpat", type=float, default=0.9)
    p.add_argument("--w_lastdigits", type=float, default=0.5)
    p.add_argument("--w_mult10", type=float, default=0.4)
    p.add_argument("--w_mult5", type=float, default=0.3)
    p.add_argument("--w_span", type=float, default=0.5)
    p.add_argument("--w_ovlp_last", type=float, default=0.6)
    return p.parse_args()

def main():
    args = parse_args()
    if not os.path.exists(args.xlsx):
        raise FileNotFoundError(f"Não encontrei o arquivo: {args.xlsx}\n"
                                f"Coloque o {DEFAULT_XLSX} na mesma pasta do script, "
                                f"ou passe --xlsx CAMINHO")

    df = load_datalake(args.xlsx)

    w = Weights(
        w_odd=args.w_odd, w_sum=args.w_sum, w_primes=args.w_primes, w_bday=args.w_bday,
        w_consec=args.w_consec, w_decpat=args.w_decpat, w_lastdigits=args.w_lastdigits,
        w_mult10=args.w_mult10, w_mult5=args.w_mult5, w_span=args.w_span, w_ovlp_last=args.w_ovlp_last
    )

    if args.dashboard:
        out_md = None
        if args.save_md:
            ensure_dir(ARTIFACT_DIR)
            out_md = os.path.join(ARTIFACT_DIR, f"dashboard_{now_tag()}.md")
        dashboard(df, out_md=out_md)

    if args.backtest:
        ensure_dir(ARTIFACT_DIR)
        out_csv = os.path.join(ARTIFACT_DIR, f"backtest_{now_tag()}.csv")
        backtest(
            df=df,
            start_idx=args.start_idx,
            n_candidates=args.n_candidates,
            top_k=TOP_K,
            weights=w,
            seed=args.seed,
            out_csv=out_csv,
        )

    if not args.dashboard and not args.backtest:
        print("Nada para fazer. Use --dashboard e/ou --backtest.")
        print("Exemplos:")
        print("  python rounds_lab.py --dashboard --save_md")
        print("  python rounds_lab.py --backtest --start_idx 200 --n_candidates 6000")

if __name__ == "__main__":
    main()
