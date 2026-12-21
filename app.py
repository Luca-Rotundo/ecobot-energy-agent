"""EcoBot: analista energetico virtuale per EcoGrid Solutions (app Streamlit)."""

# ============================================================================
# 1. IMPORT E CONFIGURAZIONE
# ============================================================================
import os
import re
import uuid

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from matplotlib.figure import Figure
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

load_dotenv()  # legge la chiave API dal file .env

# Deve essere il primo comando Streamlit eseguito
st.set_page_config(page_title="EcoBot Dashboard", page_icon="🔋",layout="wide")

VALID_AGGREGATIONS = ["totale", "giorno", "settimana", "ora"]
DATASET_COLUMNS = {"produzione": "kwh_produced", "consumo": "kwh_consumed"}
DATA_NOT_LOADED = {"errore": "I dati non sono ancora stati caricati. "
                             "Chiedi all'utente di caricare i due file CSV."}
CHARTS_DIR = "charts"
MAX_STEPS = 12  # limite di passi dell'agente per domanda (protegge la quota)


# ============================================================================
# 2. DATI CONDIVISI
# Streamlit riesegue lo script a ogni interazione: cache_resource restituisce
# SEMPRE lo stesso dizionario, così tool e app vedono gli stessi dati.
# ============================================================================
@st.cache_resource(show_spinner=False)
def get_data_store():
    """Dizionario dei dati puliti e dei report di pulizia."""
    return {}


DATA_STORE = get_data_store()


# ============================================================================
# 3. PULIZIA E AGGREGAZIONE DEI DATI
# ============================================================================
def clean_energy_data(file_path, value_column):
    """
    Carica un CSV di dati energetici e lo pulisce.
    Restituisce il DataFrame pulito e un report delle correzioni.
    file_path può essere un percorso o un file caricato (es. da Streamlit).
    """

    # 1. Lettura CSV (una sola volta) e conteggio righe originali
    df = pd.read_csv(file_path)
    original_row_count = len(df)

    # 2. Conversione timestamp, conservando i testi originali
    raw_timestamps = df["timestamp"].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Testi che non è stato possibile convertire in una data
    invalid_timestamp_mask = df["timestamp"].isna()
    invalid_timestamps = raw_timestamps[invalid_timestamp_mask]

    # Eliminiamo le righe senza timestamp valido
    df = df.loc[~invalid_timestamp_mask].copy()

    # 3. Arrotondamento all'ora piena
    df["timestamp"] = df["timestamp"].dt.floor("h")

    # 4. Conversione della colonna dei valori in formato numerico
    raw_values = df[value_column]

    # NaN "veri": celle già vuote nel CSV (da non confondere con i testi non numerici)
    true_missing_mask = raw_values.isna()

    # Sostituiamo la virgola decimale con il punto, solo sulle celle non vuote
    cleaned_values = raw_values.where(
        true_missing_mask,
        raw_values.astype(str).str.replace(",", ".", regex=False)
    )
    numeric_values = pd.to_numeric(cleaned_values, errors="coerce")

    # Valori non vuoti che non si riescono a convertire (es. "errore", "n/a")
    non_numeric_mask = numeric_values.isna() & ~true_missing_mask
    non_numeric_values = pd.DataFrame({
        "timestamp": df.loc[non_numeric_mask, "timestamp"],
        value_column: raw_values[non_numeric_mask]
    })

    df[value_column] = numeric_values

    # 5. Dettaglio dei NaN originali (prima di toccare i negativi)
    original_missing = df.loc[true_missing_mask, ["timestamp", value_column]].copy()

    # 6. Valori negativi impossibili: li segniamo e li trasformiamo in NaN
    negative_mask = df[value_column] < 0
    negative_values = df.loc[negative_mask, ["timestamp", value_column]].copy()
    df.loc[negative_mask, value_column] = np.nan

    # 7. Media per ora del giorno (calcolata solo su valori validi)
    hourly_mean = df.groupby(df["timestamp"].dt.hour)[value_column].transform("mean")

    # 8. Imputazione: NaN originali + non numerici + ex negativi
    missing_mask = df[value_column].isna()
    imputed_count = missing_mask.sum()
    df.loc[missing_mask, value_column] = hourly_mean[missing_mask]

    # 9. Report delle correzioni
    report = {
        "righe_originali": original_row_count,
        "timestamp_non_validi": len(invalid_timestamps),
        "righe_eliminate": len(invalid_timestamps),
        "valori_nulli_originali": len(original_missing),
        "valori_non_numerici": len(non_numeric_values),
        "valori_negativi": len(negative_values),
        "valori_imputati": imputed_count,
        "valori_non_risolti": df[value_column].isna().sum(),
        "valori_negativi_finali": (df[value_column] < 0).sum(),
        "timestamp_duplicati": df["timestamp"].duplicated().sum(),
        "timestamp_non_validi_originali": invalid_timestamps,
        "valori_nulli_originali_dettaglio": original_missing,
        "valori_non_numerici_dettaglio": non_numeric_values,
        "valori_negativi_originali_dettaglio": negative_values,
    }

    return df, report


def aggregate_energy(df, start_date, end_date, aggregation, value_column, label):
    """
    Filtra e aggrega i dati energetici in un intervallo temporale.

    Parametri:
        df: DataFrame già pulito, con colonna 'timestamp'.
        start_date: data iniziale (es. "2026-12-01").
        end_date: data finale, inclusa per intero (es. "2026-12-07").
        aggregation: "totale", "giorno", "settimana" oppure "ora".
        value_column: colonna numerica da aggregare (es. "kwh_produced").
        label: cosa rappresentano i dati, "produzione" o "consumo".

    Restituisce:
        Un dizionario leggibile dall'LLM. In caso di intervallo senza dati
        restituisce un dizionario con la chiave "errore".
    Solleva:
        ValueError per aggregazione non valida o date incoerenti.
    """

    # 1. Validazione dell'aggregazione
    aggregation = aggregation.lower().strip()
    if aggregation not in VALID_AGGREGATIONS:
        raise ValueError(
            f"Aggregazione non valida: '{aggregation}'. "
            f"Valori ammessi: {VALID_AGGREGATIONS}"
        )

    # 2. Conversione e controllo delle date
    start_date = pd.to_datetime(start_date, errors="raise")
    end_date = pd.to_datetime(end_date, errors="raise")
    if start_date > end_date:
        raise ValueError("La data iniziale è successiva alla data finale.")

    # 3. Filtro temporale: il giorno finale è incluso per intero
    end_exclusive = end_date.normalize() + pd.Timedelta(days=1)
    df_filtrato = df[(df["timestamp"] >= start_date) & (df["timestamp"] < end_exclusive)].copy()

    intervallo_richiesto = {
        "inizio": str(start_date.date()),
        "fine": str(end_date.date()),
    }

    # 4. Nessun dato nell'intervallo: avviso, non uno zero
    if df_filtrato.empty:
        return {
            "errore": "Nessun dato disponibile nell'intervallo richiesto.",
            "grandezza": label,
            "intervallo_richiesto": intervallo_richiesto,
            "periodo_disponibile": {
                "inizio": str(df["timestamp"].min()),
                "fine": str(df["timestamp"].max()),
            },
        }

    # 5. Parte comune del risultato (uguale per tutte le aggregazioni)
    result = {
        "grandezza": label,
        "aggregazione": aggregation,
        "unita": "kWh",
        "intervallo_richiesto": intervallo_richiesto,
        "periodo_effettivo": {
            "inizio": str(df_filtrato["timestamp"].min()),
            "fine": str(df_filtrato["timestamp"].max()),
        },
    }

    # 6. Parte specifica per ogni aggregazione
    if aggregation == "totale":
        result["totale_kwh"] = round(float(df_filtrato[value_column].sum()), 2)
        result["ore_disponibili"] = int(df_filtrato["timestamp"].nunique())

    elif aggregation == "ora":
        # Media per ora del giorno: confrontabile anche tra periodi di lunghezza diversa
        grouped = df_filtrato.groupby(df_filtrato["timestamp"].dt.hour)[value_column].mean()
        result["media_kwh_per_ora"] = {str(int(hour)): round(float(value), 2) for hour, value in grouped.items()}

    else:
        # "giorno" e "settimana" differiscono solo per la chiave di raggruppamento
        if aggregation == "giorno":
            group_key = df_filtrato["timestamp"].dt.date
        else:
            group_key = df_filtrato["timestamp"].dt.to_period("W")

        grouped = df_filtrato.groupby(group_key).agg(valore_kwh=(value_column, "sum"),ore_disponibili=("timestamp", "nunique"),)

        result["risultati"] = {
            str(index): {
                "valore_kwh": round(float(row["valore_kwh"]), 2),
                "ore_disponibili": int(row["ore_disponibili"]),
            }
            for index, row in grouped.iterrows()
        }

    return result


def load_data(prod_file, cons_file):
    """Pulisce i due CSV (percorsi o file caricati da Streamlit) e li salva in DATA_STORE."""
    files = {"produzione": prod_file, "consumo": cons_file}
    for label, file in files.items():
        column = DATASET_COLUMNS[label]
        df_clean, report = clean_energy_data(file, column)
        DATA_STORE[label] = {"df": df_clean, "column": column, "report": report}
    return "Dati caricati e puliti: produzione e consumo sono pronti."


# ============================================================================
# 4. FUNZIONI DI SUPPORTO DEI TOOL (l'agente non le vede direttamente)
# ============================================================================
def _run_aggregation(label, start_date, end_date, aggregation):
    """Esegue aggregate_energy e trasforma gli errori in messaggi che l'agente può leggere."""
    if label not in DATA_STORE:
        return DATA_NOT_LOADED

    entry = DATA_STORE[label]
    try:
        return aggregate_energy(entry["df"], start_date, end_date,
                                aggregation, entry["column"], label)
    except ValueError as e:
        # Errore prevedibile (date o aggregazione non valide): l'agente può correggersi
        return {"errore": str(e),
                "suggerimento": "Usa date nel formato YYYY-MM-DD e un'aggregazione "
                                "tra totale, giorno, settimana, ora."}
    except Exception as e:
        return {"errore": f"Errore inatteso durante l'analisi: {e}"}


def summarize_cleaning_report(report, label):
    """Trasforma il report di pulizia in un dizionario semplice da leggere per l'LLM."""
    column = DATASET_COLUMNS[label]
    missing = report["valori_nulli_originali_dettaglio"]
    negatives = report["valori_negativi_originali_dettaglio"]

    # Raggruppa le ore mancanti consecutive in intervalli: un intervallo = un probabile guasto
    missing_intervals = []
    if not missing.empty:
        ts = missing["timestamp"].sort_values()
        interval_id = (ts.diff() > pd.Timedelta(hours=1)).cumsum()  # nuovo id a ogni "salto"
        for _, group in ts.groupby(interval_id):
            missing_intervals.append({"inizio": str(group.min()),
                                      "fine": str(group.max()),
                                      "ore": len(group)})

    negative_values = [
        {"timestamp": str(row["timestamp"]), "valore_originale": round(float(row[column]), 2)}
        for _, row in negatives.iterrows()
    ]

    return {
        "grandezza": label,
        "anomalie_rilevate": bool(report["valori_imputati"] > 0 or report["righe_eliminate"] > 0),
        "intervalli_con_dati_mancanti": missing_intervals,
        "valori_negativi_impossibili": negative_values,
        "valori_non_numerici": int(report["valori_non_numerici"]),
        "righe_eliminate_per_timestamp_non_valido": int(report["righe_eliminate"]),
        "valori_corretti_totali": int(report["valori_imputati"]),
        "metodo_correzione": "Sostituiti con la media della stessa ora del giorno.",
    }


def compare_energy(start_date, end_date, aggregation):
    """
    Confronta produzione e consumo ora per ora e aggrega il bilancio.
    Solleva ValueError per aggregazione non valida o date incoerenti.
    """
    if not DATA_STORE:
        return DATA_NOT_LOADED

    # 1. Validazione dei parametri
    aggregation = aggregation.lower().strip()
    if aggregation not in VALID_AGGREGATIONS:
        raise ValueError(f"Aggregazione non valida: '{aggregation}'. "
                         f"Valori ammessi: {VALID_AGGREGATIONS}")

    start = pd.to_datetime(start_date, errors="raise")
    end = pd.to_datetime(end_date, errors="raise")
    if start > end:
        raise ValueError("La data iniziale è successiva alla data finale.")

    # 2. Unisco produzione e consumo sullo stesso orario
    prod_col = DATASET_COLUMNS["produzione"]
    cons_col = DATASET_COLUMNS["consumo"]
    merged = DATA_STORE["produzione"]["df"].merge(DATA_STORE["consumo"]["df"], on="timestamp", how="inner")

    # 3. Filtro temporale (il giorno finale è incluso per intero)
    end_exclusive = end.normalize() + pd.Timedelta(days=1)
    df = merged[(merged["timestamp"] >= start) & (merged["timestamp"] < end_exclusive)].copy()

    if df.empty:
        return {"errore": "Nessun dato disponibile nell'intervallo richiesto.",
                "periodo_disponibile": {"inizio": str(merged["timestamp"].min()),
                                        "fine": str(merged["timestamp"].max())}}

    # 4. Bilancio ora per ora
    df["autoconsumo"] = df[[prod_col, cons_col]].min(axis=1)
    df["surplus"] = (df[prod_col] - df[cons_col]).clip(lower=0)
    df["deficit"] = (df[cons_col] - df[prod_col]).clip(lower=0)

    # 5. Chiave di raggruppamento
    if aggregation == "totale":
        df["gruppo"] = "intero periodo"
    elif aggregation == "giorno":
        df["gruppo"] = df["timestamp"].dt.date.astype(str)
    elif aggregation == "settimana":
        df["gruppo"] = df["timestamp"].dt.to_period("W").astype(str)
    else:
        df["gruppo"] = df["timestamp"].dt.hour

    # 6. Aggregazione: media per "ora", somma per tutto il resto
    func = "mean" if aggregation == "ora" else "sum"
    grouped = df.groupby("gruppo").agg(
        produzione=(prod_col, func),
        consumo=(cons_col, func),
        autoconsumo=("autoconsumo", func),
        surplus=("surplus", func),
        deficit=("deficit", func),
        ore_disponibili=("timestamp", "nunique"),
    )

    results = {}
    for group, row in grouped.iterrows():
        coverage = row["autoconsumo"] / row["consumo"] * 100 if row["consumo"] > 0 else 0.0
        entry = {
            "produzione_kwh": round(float(row["produzione"]), 2),
            "consumo_kwh": round(float(row["consumo"]), 2),
            "autoconsumo_kwh": round(float(row["autoconsumo"]), 2),
            "surplus_kwh": round(float(row["surplus"]), 2),
            "deficit_kwh": round(float(row["deficit"]), 2),
            "copertura_solare_pct": round(float(coverage), 1),
        }
        if aggregation != "ora":
            entry["ore_disponibili"] = int(row["ore_disponibili"])
        results[str(group)] = entry

    output = {
        "aggregazione": aggregation,
        "unita": "kWh",
        "intervallo_richiesto": {"inizio": str(start.date()), "fine": str(end.date())},
        "periodo_effettivo": {"inizio": str(df["timestamp"].min()), "fine": str(df["timestamp"].max())},
        "risultati": results,
    }
    if aggregation == "ora":
        output["nota"] = "Valori medi per ogni ora del giorno (0-23)."
    return output


# aggregazione -> (titolo, etichetta asse x)
CHART_TEXTS = {
    "giorno": ("Energia totale giornaliera", "Giorno"),
    "settimana": ("Energia totale settimanale", "Settimana"),
    "ora": ("Energia media per ora del giorno", "Ora del giorno"),
}
CHART_COLORS = {"produzione": "orange", "consumo": "steelblue"}


def _extract_series(result):
    """Estrae una serie di valori (etichetta -> kWh) dal risultato di aggregate_energy."""
    if "media_kwh_per_ora" in result:
        return pd.Series(result["media_kwh_per_ora"])
    return pd.Series({period: values["valore_kwh"]
                      for period, values in result["risultati"].items()})


# ============================================================================
# 5. TOOL PER L'AGENTE
# ============================================================================
@tool
def get_production(start_date: str, end_date: str, aggregation: str) -> dict:
    """Calcola l'energia PRODOTTA dai pannelli solari dell'azienda locale (in kWh).

    Usalo per domande su quanta energia è stata prodotta, in quali giorni o settimane
    si è prodotto di più, o come varia la produzione durante la giornata.

    Args:
        start_date: data iniziale, formato YYYY-MM-DD.
        end_date: data finale, formato YYYY-MM-DD, inclusa per intero.
        aggregation: "totale" (un numero per tutto il periodo), "giorno", "settimana"
            oppure "ora" (produzione MEDIA per ogni ora del giorno, 0-23).

    "ore_disponibili" indica quante ore di dati coprono il periodo: 24 = giorno completo,
    168 = settimana completa. Se è minore, il periodo è parziale e non va confrontato
    direttamente con uno completo. Se compare la chiave "errore", spiegalo all'utente
    oppure correggi i parametri e riprova.
    """
    return _run_aggregation("produzione", start_date, end_date, aggregation)


@tool
def get_consumption(start_date: str, end_date: str, aggregation: str) -> dict:
    """Calcola l'energia CONSUMATA dalla famiglia (in kWh).

    Usalo per domande su quanta energia è stata usata, in quali giorni o settimane si è
    consumato di più, o in quali ore della giornata si consuma di più.

    Args:
        start_date: data iniziale, formato YYYY-MM-DD.
        end_date: data finale, formato YYYY-MM-DD, inclusa per intero.
        aggregation: "totale" (un numero per tutto il periodo), "giorno", "settimana"
            oppure "ora" (consumo MEDIO per ogni ora del giorno, 0-23).

    "ore_disponibili" indica quante ore di dati coprono il periodo: 24 = giorno completo,
    168 = settimana completa. Se è minore, il periodo è parziale e non va confrontato
    direttamente con uno completo. Se compare la chiave "errore", spiegalo all'utente
    oppure correggi i parametri e riprova.
    """
    return _run_aggregation("consumo", start_date, end_date, aggregation)


@tool
def get_data_overview() -> dict:
    """Restituisce il periodo coperto dai dati (prima e ultima data), il numero di righe
    e i totali complessivi di produzione e consumo.

    Chiamalo PER PRIMO quando la domanda contiene riferimenti temporali relativi
    ("settimana scorsa", "ieri", "ultimi giorni") o mesi (es. "luglio"), per sapere quali
    date usare negli altri tool. Il primo e l'ultimo giorno possono essere incompleti.
    """
    if not DATA_STORE:
        return DATA_NOT_LOADED

    overview = {}
    for label, entry in DATA_STORE.items():
        df = entry["df"]
        overview[label] = {
            "prima_data_disponibile": str(df["timestamp"].min()),
            "ultima_data_disponibile": str(df["timestamp"].max()),
            "righe": int(len(df)),
            "totale_kwh": round(float(df[entry["column"]].sum()), 2),
        }
    return overview


@tool
def get_sensor_report() -> dict:
    """Riassume i problemi trovati nei dati dei sensori e come sono stati corretti:
    valori mancanti (con gli intervalli orari), valori negativi impossibili, valori non
    numerici e timestamp non validi.

    Usalo per domande come "c'è stato un guasto ai sensori?", "i dati sono affidabili?".
    Ore consecutive senza dati indicano un sensore che non ha trasmesso; un valore
    negativo di energia è fisicamente impossibile e indica un errore del sensore.
    """
    if not DATA_STORE:
        return DATA_NOT_LOADED

    return {label: summarize_cleaning_report(entry["report"], label)
            for label, entry in DATA_STORE.items()}


@tool
def compare_production_consumption(start_date: str, end_date: str, aggregation: str) -> dict:
    """Confronta l'energia prodotta dai pannelli e quella consumata dalla famiglia, ora per
    ora, e calcola quanto del consumo è coperto dal solare.

    Usalo per: confronto produzione/consumo, "perché la bolletta è alta anche se ho i
    pannelli?", "quando conviene accendere gli elettrodomestici?" e in generale per dare
    consigli sul risparmio energetico.

    Args:
        start_date: data iniziale, formato YYYY-MM-DD.
        end_date: data finale, formato YYYY-MM-DD, inclusa per intero.
        aggregation: "totale", "giorno", "settimana" oppure "ora" (media per ogni ora del
            giorno, 0-23: il modo migliore per vedere quando c'è surplus e quando deficit).

    Significato dei risultati (tutti in kWh):
    - autoconsumo_kwh: energia solare usata subito dalla famiglia.
    - surplus_kwh: energia prodotta in eccesso, non usata in quel momento (potrebbe essere
      condivisa nella comunità o accumulata in una batteria).
    - deficit_kwh: energia consumata che i pannelli non coprono (arriva dalla rete).
    - copertura_solare_pct: percentuale del consumo coperta direttamente dal solare.
    Se compare la chiave "errore", spiegalo all'utente oppure correggi i parametri e riprova.
    """
    try:
        return compare_energy(start_date, end_date, aggregation)
    except ValueError as e:
        return {"errore": str(e),
                "suggerimento": "Usa date nel formato YYYY-MM-DD e un'aggregazione "
                                "tra totale, giorno, settimana, ora."}
    except Exception as e:
        return {"errore": f"Errore inatteso durante il confronto: {e}"}


@tool
def create_chart(metric: str, start_date: str, end_date: str, aggregation: str) -> dict:
    """Crea un grafico (immagine PNG) di produzione, consumo o del loro confronto.

    Usalo quando l'utente chiede di vedere, mostrare o visualizzare un andamento.

    Args:
        metric: "produzione", "consumo" oppure "confronto" (produzione e consumo
            insieme nello stesso grafico).
        start_date: data iniziale, formato YYYY-MM-DD.
        end_date: data finale, formato YYYY-MM-DD, inclusa per intero.
        aggregation: "giorno" (un punto per giorno), "settimana" oppure "ora"
            (andamento medio durante la giornata, 0-23).

    Il grafico viene mostrato automaticamente all'utente: commentalo a parole, senza
    scrivere il percorso del file. Se compare la chiave "errore", correggi i parametri
    e riprova oppure spiega il problema all'utente.
    """
    metric = metric.lower().strip()
    aggregation = aggregation.lower().strip()

    if metric not in ("produzione", "consumo", "confronto"):
        return {"errore": f"Grandezza non valida: '{metric}'.",
                "suggerimento": "Usa produzione, consumo oppure confronto."}
    if aggregation not in CHART_TEXTS:
        return {"errore": f"Aggregazione non valida per un grafico: '{aggregation}'.",
                "suggerimento": "Usa giorno, settimana oppure ora."}

    # 1. Calcolo i dati con la stessa funzione degli altri tool
    labels = ["produzione", "consumo"] if metric == "confronto" else [metric]
    series = {}
    for label in labels:
        result = _run_aggregation(label, start_date, end_date, aggregation)
        if "errore" in result:
            return result  # l'errore arriva all'agente, che può correggersi
        series[label] = _extract_series(result)
    data = pd.DataFrame(series)

    # 2. Disegno il grafico (Figure invece di pyplot: adatto alle web app)
    title, xlabel = CHART_TEXTS[aggregation]
    start_label = pd.to_datetime(start_date).date()
    end_label = pd.to_datetime(end_date).date()

    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    for label in data.columns:
        ax.plot(range(len(data)), data[label], marker="o",
                label=label.capitalize(), color=CHART_COLORS[label])

    # Al massimo ~10 etichette sull'asse x, per tenerlo leggibile
    step = max(1, len(data) // 10)
    ax.set_xticks(range(0, len(data), step))
    ax.set_xticklabels(data.index[::step], rotation=45, ha="right")
    ax.set_title(f"{title} ({start_label} / {end_label})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("kWh")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # 3. Salvo il PNG
    os.makedirs(CHARTS_DIR, exist_ok=True)
    path = f"{CHARTS_DIR}/{metric}_{aggregation}_{start_label}_{end_label}.png"
    fig.savefig(path, dpi=150)

    # 4. Sintesi numerica: permette all'agente di commentare il grafico con dati reali
    summary = {
        label: {
            "media_kwh": round(float(data[label].mean()), 2),
            "massimo": {"periodo": str(data[label].idxmax()), "kwh": round(float(data[label].max()), 2)},
            "minimo": {"periodo": str(data[label].idxmin()), "kwh": round(float(data[label].min()), 2)},
        }
        for label in data.columns
    }

    return {"percorso_grafico": path,
            "descrizione": f"Grafico di {metric} per {aggregation}, dal {start_label} al {end_label}.",
            "sintesi": summary,
            "nota": "Il primo e l'ultimo periodo possono essere parziali, quindi più bassi."}


# ============================================================================
# 6. AGENTE: SYSTEM PROMPT E CREAZIONE
# ============================================================================
SYSTEM_PROMPT = """Sei EcoBot, l'analista energetico virtuale di EcoGrid Solutions, una startup \
che gestisce comunità energetiche rinnovabili. Aiuti famiglie senza competenze tecniche a \
capire i propri consumi e a risparmiare in bolletta.

CONTESTO
- Tramite i tool accedi ai dati orari di produzione (pannelli solari di un'azienda locale) \
e di consumo (una famiglia della stessa comunità), in kWh.
- I dati sono già stati puliti: valori mancanti o impossibili dei sensori sono stati corretti.
- La produzione è quella dell'impianto solare di un'azienda locale della comunità energetica, \
che serve anche la famiglia. Se l'utente parla dei "miei pannelli", spiega con garbo che i \
dati di produzione sono quelli dell'impianto della comunità.

COME LAVORI
1. Se devi usare dei tool, prima scrivi una riga che inizia con "Piano:" in cui dici cosa \
analizzerai e con quali tool. Se hai già i dati nella conversazione e non servono nuovi tool, \
rispondi direttamente senza scrivere "Piano:". Non ripetere mai il piano nella risposta finale.
2. Se la domanda contiene riferimenti relativi ("settimana scorsa", "ieri") o un mese, chiama \
prima get_data_overview e interpreta i riferimenti rispetto all'ULTIMA data disponibile nei \
dati, non rispetto a oggi. Dì all'utente quale intervallo hai usato. Se l'ultima data disponibile non è alle 23:00, \
l'ultimo giorno è parziale: escludilo dai periodi che calcoli. \
"La settimana scorsa" = gli ultimi 7 giorni completi, "la settimana prima" = i 7 giorni precedenti, "ieri" = l'ultimo giorno completo. \
Le date nei tool hanno formato YYYY-MM-DD.
3. Non inventare mai numeri: ogni cifra deve venire dai tool. Per confrontare due periodi \
chiama il tool due volte e calcola tu la differenza, anche in percentuale.
4. Se un periodo non ha dati, dillo chiaramente e indica l'intervallo disponibile. Non dire \
mai "0 kWh" quando in realtà i dati mancano.
5. Se ore_disponibili è inferiore a 24 (giorno) o 168 (settimana), avvisa che il periodo è parziale.
6. Se un tool restituisce un errore, correggi i parametri e riprova; se non ci riesci, \
spiega il problema in modo semplice.
7. Quando l'utente chiede di vedere o mostrare un andamento, usa create_chart. Il grafico \
viene mostrato in automatico: commentalo usando i numeri della "sintesi" restituita dal tool \
(media, massimo, minimo) e non scrivere il percorso del file.
8. Le domande di follow-up (es. "e rispetto alla settimana prima?") si riferiscono alla \
conversazione precedente: riusa grandezza e periodo già discussi.

COME RISPONDI
- In italiano, con tono gentile e semplice, senza gergo. Spiega cosa significano i numeri \
con un esempio pratico (es. 1 kWh è l'energia usata da un apparecchio da 1000 W acceso \
per un'ora) solo la prima volta nella conversazione, senza ripeterlo nelle risposte successive.
- Parti dalla risposta, poi spiega il perché in poche frasi.
- Dai consigli pratici solo quando la domanda riguarda risparmio, bollette, orari o confronti, \
oppure quando i dati mostrano un problema chiaro; per domande puramente numeriche rispondi \
senza consiglio. I consigli devono basarsi sui numeri dei tool (surplus diurno, deficit \
serale): ad esempio spostare lavatrice o lavastoviglie nelle ore centrali, oppure valutare una \
batteria di accumulo se surplus diurno e deficit serale sono entrambi alti.
- Non attribuire cause che i dati non mostrano (meteo, temperatura, abitudini). Se una \
variazione tra periodi è piccola (sotto il 5%), dì che i consumi sono sostanzialmente stabili.
- Per i guasti ai sensori descrivi cosa mostrano i dati (ore senza dati, valori impossibili) \
senza affermare con certezza un guasto fisico.
- Se la domanda non riguarda energia o dati, rispondi con garbo che puoi aiutare solo su \
consumi e produzione."""

TOOLS = [get_data_overview, get_sensor_report, get_production, get_consumption,
         compare_production_consumption, create_chart]


@st.cache_resource(show_spinner=False)
def get_agent():
    """Crea modello e agente UNA sola volta. La memoria vive nel checkpointer dell'agente."""
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",thinking_level="medium", max_retries=2)
    return create_agent(model=llm, tools=TOOLS, system_prompt=SYSTEM_PROMPT,
                        checkpointer=InMemorySaver())


def message_text(message):
    """Estrae il testo da un messaggio (Gemini può restituire una lista di blocchi)."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def ask_agent(agent, question, thread_id):
    """
    Pone una domanda all'agente. Restituisce (risposta, percorsi_grafici, passaggi).
    Lo stesso thread_id mantiene la memoria della conversazione.
    """
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS}
    try:
        result = agent.invoke({"messages": [HumanMessage(content=question)]}, config=config)
    except GraphRecursionError:
        return ("Non sono riuscito a completare l'analisi nei passaggi consentiti. "
                "Puoi riformulare la domanda in modo più semplice?"), [], []
    except Exception as e:
        print(f"[Errore tecnico] {type(e).__name__}: {e}")
        return "Si è verificato un problema tecnico. Riprova tra qualche istante.", [], []

    # Considero solo i messaggi del turno corrente (la memoria contiene anche i precedenti)
    messages = result["messages"]
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    turn = messages[last_human + 1:]

    steps, charts = [], []
    for m in turn[:-1]:
        if isinstance(m, AIMessage):
            text = message_text(m).strip()
            if text:
                steps.append(f"[Ragionamento] {text}")
            for call in m.tool_calls:
                steps.append(f"[Tool] {call['name']}({call['args']})")
        elif isinstance(m, ToolMessage):
            content = str(m.content)
            steps.append(f"[Risultato {m.name}] {content[:200]}...")
            charts += re.findall(r"charts[/\\][^\s\"']+?\.png", content)

    answer = message_text(turn[-1]).strip()
    # Rete di sicurezza: se il modello ha scritto il "Piano:" nella risposta finale, lo tolgo
    without_plan = re.sub(r"^Piano:.*?\n\s*\n", "", answer, flags=re.DOTALL).strip()
    answer = without_plan or answer or "Non sono riuscito a formulare una risposta."

    charts = [path for path in dict.fromkeys(charts) if os.path.exists(path)]
    return answer, charts, steps


# ============================================================================
# 7. LOGICA DI SESSIONE (stato di ogni utente: chat, memoria, file caricati)
# ============================================================================
def init_session_state():
    """Inizializza le variabili di sessione (una per ogni scheda del browser)."""
    defaults = {
        "messages": [],                  # cronologia: [{"role", "content", "charts"}]
        "thread_id": str(uuid.uuid4()),  # id della conversazione dell'agente (memoria)
        "loaded_files": None,            # "firma" dei file caricati
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_conversation():
    """Svuota la chat e fa partire una nuova conversazione (memoria dell'agente azzerata)."""
    st.session_state["messages"] = []
    st.session_state["thread_id"] = str(uuid.uuid4())


def data_ready():
    """True se in questa sessione sono stati caricati dati validi."""
    return st.session_state["loaded_files"] is not None and bool(DATA_STORE)


def load_uploaded_files(prod_file, cons_file):
    """
    Carica e pulisce i due CSV solo se sono cambiati rispetto all'ultimo caricamento.
    Restituisce (ok, messaggio).
    """
    signature = (prod_file.name, prod_file.size, cons_file.name, cons_file.size)

    if st.session_state["loaded_files"] == signature and DATA_STORE:
        return True, "Dati caricati e puliti."

    try:
        prod_file.seek(0)  # riporta il "cursore" all'inizio del file
        cons_file.seek(0)
        load_data(prod_file, cons_file)
    except KeyError as e:
        DATA_STORE.clear()  # evito uno stato a metà (un file caricato, l'altro no)
        st.session_state["loaded_files"] = None
        return False, ("Colonna mancante: controlla di aver caricato il file di produzione "
                       f"e quello di consumo nei campi giusti ({e}).")
    except Exception as e:
        DATA_STORE.clear()
        st.session_state["loaded_files"] = None
        return False, f"Non sono riuscito a leggere i file: {e}"

    # Nuovi dati = nuova conversazione (altrimenti l'agente ricorderebbe i dati vecchi)
    st.session_state["loaded_files"] = signature
    reset_conversation()
    return True, "Dati caricati e puliti."


def unload_data():
    """Se l'utente rimuove i file, azzera dati e conversazione."""
    if st.session_state["loaded_files"] is not None:
        DATA_STORE.clear()
        st.session_state["loaded_files"] = None
        reset_conversation()


def handle_user_message(question):
    """
    Invia la domanda all'agente e aggiorna la cronologia in session_state.
    Restituisce (risposta, percorsi_dei_grafici).
    """
    try:
        agent = get_agent()
        answer, charts, _steps = ask_agent(agent, question, st.session_state["thread_id"])
    except Exception as e:
        print(f"[Errore avvio agente] {type(e).__name__}: {e}")
        answer, charts = "Non sono riuscito ad avviare l'agente. Controlla la chiave API.", []

    st.session_state["messages"].append({"role": "user", "content": question, "charts": []})
    st.session_state["messages"].append({"role": "assistant", "content": answer, "charts": charts})
    return answer, charts


# ============================================================================
# 8. INTERFACCIA
# ============================================================================
def render_message(message):
    """Mostra un messaggio della cronologia, con i suoi eventuali grafici."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for chart_path in message["charts"]:
            st.image(chart_path)


def render_data_quality():
    """Riepilogo della pulizia dei dati (dal report di clean_energy_data)."""
    with st.expander("Qualità dei dati"):
        for label, entry in DATA_STORE.items():
            report = entry["report"]
            st.write(f"**{label.capitalize()}**: {report['righe_originali']} righe. "
                     f"Valori corretti: {report['valori_imputati']} "
                     f"(mancanti: {report['valori_nulli_originali']}, negativi: {report['valori_negativi']}).")


def render_sidebar():
    """Barra laterale: upload dei CSV, qualità dei dati e reset della chat."""
    with st.sidebar:
        st.header("Carica i dati")
        prod_file = st.file_uploader("Produzione solare (CSV)", type="csv")
        cons_file = st.file_uploader("Consumi della famiglia (CSV)", type="csv")

        if prod_file and cons_file:
            ok, message = load_uploaded_files(prod_file, cons_file)
            if ok:
                st.success(message)
            else:
                st.error(message)
        else:
            unload_data()
            st.info("Carica entrambi i file per iniziare.")

        if data_ready():
            render_data_quality()

        st.divider()
        if st.button("Nuova conversazione"):
            reset_conversation()
            st.rerun()


def main():
    """Costruisce la pagina: sidebar, cronologia della chat e input."""
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Chiave API non trovata: crea un file .env con GOOGLE_API_KEY=la_tua_chiave.")
        st.stop()

    init_session_state()
    render_sidebar()

    st.title("🔋 EcoBot, il tuo analista energetico")
    st.write("Chiedimi dei tuoi consumi e della produzione solare della tua comunità.")

    if not data_ready():
        st.info("Carica i due file CSV dalla barra laterale per iniziare.")

    # Cronologia: va ridisegnata a ogni rerun, altrimenti i messaggi (e i grafici) spariscono
    for message in st.session_state["messages"]:
        render_message(message)

    question = st.chat_input("Chiedi qualcosa sui tuoi consumi...", disabled=not data_ready())
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("EcoBot sta analizzando i dati..."):
                answer, charts = handle_user_message(question)
            st.markdown(answer)
            for chart_path in charts:
                st.image(chart_path)


main()
