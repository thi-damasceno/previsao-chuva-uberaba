"""
Previsão diária de chuva para Uberaba-MG — roda no GitHub Actions logo depois de coletar_inmet.py,
sempre que a coleta traz medições novas (verificação a cada 2 h).

Entradas do modelo:
  - medições da estação INMET A568 (hoje e dias anteriores) — dados/inmet_A568_horario.csv
  - previsão do modelo JMA GSM para amanhã (Open-Meteo)
  - nos dias sem medição do INMET, o JMA cobre a lacuna (indicado no dashboard)

Grava: docs/data/previsao.json  (previsão de amanhã + condições medidas)
       docs/data/historico.json (previsões emitidas + chuva observada depois, para verificação)
"""
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

import inmet_obs as io_
import pipeline_chuva as pc

RAIZ = Path(__file__).resolve().parent
ARQ_MODELO = RAIZ / "modelo" / "modelo_chuva_amanha.joblib"
ARQ_MAPA = RAIZ / "modelo" / "mapeamento_jma_inmet.json"
ARQ_OBS = RAIZ / "dados" / "inmet_A568_horario.csv"
DIR_DADOS = RAIZ / "docs" / "data"
ARQ_PREV = DIR_DADOS / "previsao.json"
ARQ_HIST = DIR_DADOS / "historico.json"
FUSO = ZoneInfo("America/Sao_Paulo")
HORAS_MIN_OFICIAL = 20   # mesmo critério do inmet_obs.diario para considerar o dia medido pelo INMET


def categoria(p, limiar):
    """Faixas coerentes com o limiar do modelo: a partir dele, a chuva é ao menos 'Possível'."""
    for lim, txt in [(limiar / 2, "Improvável"), (limiar, "Pouco provável"), (0.6, "Possível"), (0.8, "Provável")]:
        if p < lim:
            return txt
    return "Muito provável"


def num(x, casas=1):
    return None if x is None or pd.isna(x) else round(float(x), casas)


def salvar_json(caminho, obj):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    agora = datetime.now(FUSO)
    hoje = pd.Timestamp(agora.date())
    amanha = hoje + pd.Timedelta(days=1)

    pacote = joblib.load(ARQ_MODELO)
    mapa_json = json.loads(ARQ_MAPA.read_text(encoding="utf-8"))

    # Observações medidas (INMET) e JMA
    obs_h = io_.carregar_base(ARQ_OBS)
    obs_d = io_.diario(obs_h.loc[hoje - pd.Timedelta(days=45):]) if len(obs_h) else pd.DataFrame()
    h_obs_jma, h_prev = pc.baixar_operacional(past_days=40, forecast_days=3)
    # Features nwp_* com o mesmo lead time do treino (previous_day1); rodada recente só como reserva
    h_nwp, fonte_nwp, horas_prev1 = pc.escolher_nwp(h_obs_jma, h_prev, amanha)
    tabela, fonte, dia = pc.montar_tabela_hibrida(obs_d, h_obs_jma, h_nwp, mapa_json["variaveis"])

    fonte_hoje = fonte.get(hoje, "JMA")
    # Limiar único: sempre o do modelo (ajustado no treino com dias completos do INMET).
    limiar = pacote["limiar"]

    # Previsão oficial só quando o dia de hoje já tem horas suficientes medidas pelo INMET
    # (o modelo foi treinado com dias completos). Antes disso, a rodada é uma prévia.
    horas_hoje = int(obs_d["n_horas_precip"].get(hoje, 0)) if len(obs_d) and "n_horas_precip" in obs_d else 0
    if not len(obs_d) or "n_horas_precip" not in obs_d:
        h_loc = obs_h["precip_mm"].copy() if len(obs_h) else pd.Series(dtype=float)
        h_loc.index = h_loc.index - pd.Timedelta(hours=3)
        horas_hoje = int(h_loc.loc[str(hoje.date())].notna().sum()) if len(h_loc.loc[str(hoje.date()):]) else 0
    oficial = horas_hoje >= HORAS_MIN_OFICIAL

    prob, X = pc.prever(pacote, tabela, hoje)
    n_faltando = int(X.isna().sum())

    # Previsão do JMA para amanhã, hora a hora (horário local)
    loc = h_prev.copy()
    loc.index = loc.index - pd.Timedelta(hours=3)
    dia_am = loc.loc[str(amanha.date())]
    horario = [{"hora": t.strftime("%H:%M"),
                "chuva_mm": num(r["precipitation"], 2),
                "nuvens_pct": num(r["cloud_cover"], 0),
                "temp_c": num(r["temperature_2m"], 1)} for t, r in dia_am.iterrows()]

    # Últimos 14 dias: chuva medida (INMET); JMA só onde não houver medição
    ult = dia.loc[hoje - pd.Timedelta(days=13): hoje]
    recentes = [{"data": d.strftime("%Y-%m-%d"), "chuva_mm": num(r["precip_mm"]),
                 "fonte": "INMET" if pd.notna(obs_d["precip_mm"].get(d) if len(obs_d) else None) else "JMA",
                 "temp_max_c": num(r["temp_max_c"]), "umid_media_pct": num(r["umid_media_pct"], 0)}
                for d, r in ult.iterrows()]
    ultima_hora = obs_h.dropna(how="all").index.max() if len(obs_h) else None

    # Chuva acumulada SÓ com medições do INMET: dias completos anteriores + o que já foi medido hoje
    def chuva_medida(dias):
        anteriores = obs_d["precip_mm"].loc[hoje - pd.Timedelta(days=dias - 1): hoje - pd.Timedelta(days=1)] \
            if len(obs_d) else pd.Series(dtype=float)
        h_hoje = obs_h["precip_mm"].copy() if len(obs_h) else pd.Series(dtype=float)
        h_hoje.index = h_hoje.index - pd.Timedelta(hours=3)
        parcial_hoje = h_hoje.loc[str(hoje.date())].sum(min_count=1) if len(h_hoje.loc[str(hoje.date()):]) else None
        valores = list(anteriores.dropna()) + ([parcial_hoje] if parcial_hoje is not None and pd.notna(parcial_hoje) else [])
        return (num(sum(valores)) if valores else None), len(anteriores.dropna())

    nwp = f"nwp_{pc.MODELO}_"
    previsao = {
        "status": "ok",
        "gerado_em": agora.isoformat(timespec="minutes"),
        "data_base": str(hoje.date()),
        "data_alvo": str(amanha.date()),
        "probabilidade": round(prob, 3),
        "categoria": categoria(prob, limiar),
        "limiar": limiar,
        "vai_chover": bool(prob >= limiar),
        "oficial": oficial,
        "horas_medidas_hoje": horas_hoje,
        "horas_min_oficial": HORAS_MIN_OFICIAL,
        "jma_amanha": {
            "rodada_usada": fonte_nwp,                       # previous_day1 (igual ao treino) ou rodada_recente
            "horas_previous_day1": horas_prev1,
            "chuva_mm_previous_day1": pc.chuva_dia_mm(h_obs_jma, amanha),
            "chuva_mm_rodada_recente": pc.chuva_dia_mm(h_prev, amanha),
            "chuva_mm": num(X.get(nwp + "precip_mm")),
            "horas_chuva": num(X.get(nwp + "horas_chuva"), 0),
            "nuvens_pct": num(X.get(nwp + "nuvens_pct"), 0),
            "umid_pct": num(X.get(nwp + "umid_pct"), 0),
            "temp_max_c": num(X.get(nwp + "temp_max_c")),
        },
        "condicoes_hoje": {
            "chuva_mm": num(X.get("precip_mm")),
            "chuva_acum_7d_mm": chuva_medida(7)[0],
            "chuva_acum_30d_mm": chuva_medida(30)[0],
            "dias_medidos_7d": chuva_medida(7)[1],
            "dias_sem_chuva": num(X.get("dias_sem_chuva"), 0),
            "umid_media_pct": num(X.get("umid_media_pct"), 0),
            "temp_max_c": num(X.get("temp_max_c")),
        },
        "observacoes": {
            "fonte_hoje": fonte_hoje,
            "dias_inmet_30d": int((fonte.loc[hoje - pd.Timedelta(days=29): hoje] == "INMET").sum()),
            "ultima_medicao_utc": str(ultima_hora) if ultima_hora is not None else None,
        },
        "horario_amanha": horario,
        "ultimos_dias": recentes,
        "features_ausentes": n_faltando,
        "modelo": {"treinado_ate": pacote.get("treinado_ate"),
                   "fonte": "INMET A568 (medições) + JMA GSM via Open-Meteo (previsão para amanhã)"},
    }
    salvar_json(ARQ_PREV, previsao)

    # Histórico: uma linha por data-alvo. A rodada oficial substitui qualquer registro anterior;
    # uma prévia só entra se ainda não houver registro (cobre o caso de a rodada da noite falhar)
    # e nunca substitui uma previsão oficial.
    hist = json.loads(ARQ_HIST.read_text(encoding="utf-8")) if ARQ_HIST.exists() else []
    existente = next((h for h in hist if h["data_alvo"] == previsao["data_alvo"]), None)
    if oficial or existente is None or existente.get("previa"):
        hist = [h for h in hist if h["data_alvo"] != previsao["data_alvo"]]
        novo = {"data_alvo": previsao["data_alvo"], "probabilidade": previsao["probabilidade"],
                "limiar": limiar, "jma_chuva_mm": previsao["jma_amanha"]["chuva_mm"],
                "rodada_nwp": fonte_nwp,
                "jma_prev1_mm": previsao["jma_amanha"]["chuva_mm_previous_day1"],
                "jma_recente_mm": previsao["jma_amanha"]["chuva_mm_rodada_recente"],
                "gerado_em": previsao["gerado_em"]}
        if not oficial:
            novo["previa"] = True
        hist.append(novo)
    for h in hist:
        h["limiar"] = limiar          # limiar único em todo o histórico
        d = pd.Timestamp(h["data_alvo"])
        if d < hoje and len(obs_d) and pd.notna(obs_d["precip_mm"].get(d)):
            h["chuva_obs_mm"] = num(obs_d["precip_mm"][d])
            h["choveu"] = bool(obs_d["precip_mm"][d] >= 1)
    hist = sorted(hist, key=lambda h: h["data_alvo"])[-730:]
    salvar_json(ARQ_HIST, hist)

    print(f"NWP para amanhã: {fonte_nwp} ({horas_prev1} h de previous_day1) | "
          f"chuva JMA previous_day1: {previsao['jma_amanha']['chuva_mm_previous_day1']} mm | "
          f"rodada recente: {previsao['jma_amanha']['chuva_mm_rodada_recente']} mm")
    print(f"{previsao['data_alvo']}: {prob:.0%} ({previsao['categoria']}) | "
          f"{'oficial' if oficial else 'prévia'} ({horas_hoje} h medidas hoje) | hoje medido por: {fonte_hoje} | "
          f"dias INMET nos últimos 30: {previsao['observacoes']['dias_inmet_30d']} | features ausentes: {n_faltando}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        anterior = json.loads(ARQ_PREV.read_text(encoding="utf-8")) if ARQ_PREV.exists() else {}
        anterior.update({"status": "erro", "erro": str(e)[:300],
                         "erro_em": datetime.now(FUSO).isoformat(timespec="minutes")})
        salvar_json(ARQ_PREV, anterior)
        sys.exit(1)
