# EcoBot: analista energetico virtuale per EcoGrid Solutions

EcoBot è un agente AI basato sui dati per le comunità energetiche rinnovabili (CER). Legge i dati di produzione solare e di consumo domestico, pulisce le anomalie dei sensori IoT, risponde a domande sui dati, genera grafici e propone consigli pratici per ridurre la bolletta, con spiegazioni in italiano semplice.

Progetto finale del master start2impact "Data Science, Analytics e Agenti AI".

![EcoBot in azione](streamlit_screenshot_1.png)

## Cosa sa fare

- **Pulizia dei dati**: individua e corregge valori mancanti, valori negativi impossibili, timestamp irregolari e formati incoerenti, e conserva la traccia di ogni correzione.
- **Analisi descrittiva**: totali, confronti tra periodi, giorni e settimane migliori, andamento orario di produzione e consumo.
- **Visualizzazione**: grafici salvati come PNG (produzione, consumo o confronto) e mostrati direttamente nella chat.
- **Consigli**: interpreta i dati e suggerisce azioni concrete, per esempio spostare gli elettrodomestici nelle ore di surplus solare o valutare una batteria di accumulo.
- **Interfaccia**: web app Streamlit con upload dei CSV, chat, grafici nella conversazione e memoria delle domande precedenti.

## Contenuto della consegna

| File | Descrizione |
|---|---|
| `agent.ipynb` | Parte 1: sviluppo dell'agente (dati, EDA, pulizia, tool, prompt, test). Parte 2: app Streamlit |
| `.env` | File dei secret con la chiave API (segnaposto da sostituire) |
| `requirements.txt` | Librerie necessarie |
| `README.md` | Questa documentazione |
| `streamlit_screenshot.png` | Screenshot dell'app in funzione |

Durante l'esecuzione del notebook vengono generati anche: i due CSV di dati (`solar_production_raw.csv` e `household_consumption.csv`), il file `app.py` (scritto dalla cella `%%writefile`) e la cartella `charts/` con i grafici.

## Architettura

**Agente singolo con sei tool.** Il problema è un'analisi dati lineare con strumenti ben definiti: basta un agente che decide quali tool chiamare (ciclo ragionamento-azione-osservazione di LangChain). Un sistema multi-agente aggiungerebbe chiamate al modello, latenza e consumo di quota senza un beneficio reale.

```
Utente  ->  Streamlit (chat, upload, grafici)
                |
                v
        Agente EcoBot (Gemini + system prompt + memoria)
                |
                v
   Tool (get_*, compare_*, create_chart)  ->  DATA_STORE (dati puliti + report di pulizia)
```

### Tool dell'agente

| Tool | Funzione |
|---|---|
| `get_data_overview` | Periodo coperto dai dati, righe e totali. Serve a interpretare "settimana scorsa" o "luglio" |
| `get_sensor_report` | Anomalie dei sensori trovate e corrette (ore senza dati, valori impossibili) |
| `get_production` | Energia prodotta dall'impianto dell'azienda locale |
| `get_consumption` | Energia consumata dalla famiglia |
| `compare_production_consumption` | Bilancio ora per ora: autoconsumo, surplus, deficit, copertura solare |
| `create_chart` | Grafici PNG di produzione, consumo o confronto, con una sintesi numerica per commentarli |

### Scelte progettuali

- **Pulizia dei dati**: i valori negativi diventano mancanti, poi ogni valore mancante è sostituito con la media della stessa ora del giorno (positiva di giorno, zero di notte). L'ordine evita che un valore impossibile distorca la media. Il report delle correzioni permette di rispondere a "c'è stato un guasto ai sensori?".
- **Pochi tool parametrici** (date e tipo di aggregazione) invece di molti tool specifici: un modello leggero sceglie meglio tra pochi tool ben descritti.
- **Errori come testo**: i tool non sollevano eccezioni, restituiscono un messaggio con la chiave `errore`. L'agente lo legge, corregge i parametri e riprova (auto-correzione). Un periodo senza dati non restituisce mai "0 kWh", ma l'intervallo realmente disponibile.
- **Periodi parziali**: i risultati per giorno e settimana riportano le ore di dati disponibili, così l'agente segnala i periodi incompleti.
- **System prompt strutturato** (contesto, modo di lavorare, stile delle risposte): tono gentile, spiegazioni semplici, nessun numero inventato, consigli basati sui dati.
- **Ragionamento pianificato**: prima di usare i tool l'agente scrive una riga "Piano:" con ciò che analizzerà.
- **Memoria**: `InMemorySaver` con un `thread_id` per conversazione, quindi i follow-up come "e rispetto alla settimana prima?" funzionano.
- **Protezioni**: limite di passaggi per domanda e gestione delle eccezioni (quota esaurita, errori di rete) con messaggi comprensibili.
- **Streamlit**: `st.session_state` conserva chat, `thread_id` e file caricati di ogni utente; `st.cache_resource` crea una sola volta l'agente e il dizionario dei dati condiviso con i tool.

Modello utilizzato: `gemini-3.5-flash-lite` (Google Gemini) con livello di thinking `medium`.

## Installazione

**Prerequisiti**: Python 3.12 (consigliato Anaconda) e una chiave API di Google Gemini, che si ottiene da Google AI Studio (il piano gratuito è sufficiente).

```bash
conda create -n ecobot python=3.12
conda activate ecobot
pip install -r requirements.txt
```

**Chiave API.** Il file `.env` incluso nella consegna contiene un segnaposto. Sostituiscilo con la tua chiave:

```
GOOGLE_API_KEY=la_tua_chiave
```

La chiave non è mai scritta nel codice. Il file `.env` deve stare nella stessa cartella di `agent.ipynb` (e di `app.py`).

## Istruzioni di esecuzione

### A) Notebook (`agent.ipynb`)

1. Avvia Jupyter dalla cartella del progetto, con l'ambiente attivo: `jupyter notebook`.
2. Apri `agent.ipynb` e seleziona il kernel dell'ambiente `ecobot`.
3. Esegui le celle in ordine, dall'alto. La cella di generazione crea i due CSV con la data di oggi, quindi le date (e di conseguenza i numeri) cambiano a ogni generazione.

Le celle con `demo(...)` nella sezione "Test dell'agente" interrogano il modello e consumano quota API. Le altre (EDA, pulizia, aggregazione, tool e relative verifiche) non chiamano il modello.

### B) Applicazione Streamlit

1. Nel notebook esegui le celle fino alla cella `%%writefile app.py`: compare `Writing app.py`.
2. Da terminale, nella cartella del progetto e con l'ambiente attivo:

```bash
streamlit run app.py
```

3. Si apre il browser su `http://localhost:8501`. Nella barra laterale carica `solar_production_raw.csv` nel campo della produzione e `household_consumption.csv` in quello dei consumi.
4. Scrivi le domande nella chat.

In alternativa, l'ultima cella del notebook (`!streamlit run app.py`) fa la stessa cosa, ma resta occupata finché il server è attivo. Per fermare l'app: `Ctrl+C` nel terminale. Dopo aver modificato il codice, riesegui la cella `%%writefile` e riavvia l'app, perché l'agente è in cache.

## Esempi di utilizzo

Domande provate con successo nel notebook e nell'app:

| Domanda | Cosa fa EcoBot |
|---|---|
| "Quanta energia ho consumato in totale?" | Consulta la panoramica dei dati e risponde con il totale del periodo disponibile |
| "Quanto è stato prodotto nel mese di luglio?" | Spiega che i dati non coprono luglio e indica il periodo disponibile, senza rispondere "0 kWh" |
| "C'è stato un guasto ai sensori?" | Usa il report di pulizia: 6 ore consecutive senza dati e un valore negativo impossibile (-5 kWh) nella produzione, corretti con la media oraria. Non afferma con certezza un guasto fisico |
| "Perché la mia bolletta è alta anche se ho i pannelli solari?" | Confronta produzione e consumo ora per ora: surplus di giorno, consumi serali quando i pannelli non producono. Consiglia di spostare i consumi nelle ore centrali o di valutare una batteria |
| "Mostrami l'andamento dei consumi" | Crea il grafico, lo mostra nella chat e lo commenta con media, massimo e minimo |
| "Fammi vedere il confronto tra produzione e consumi nel corso della giornata" | Crea il grafico di confronto per ora del giorno |
| "Quanto ho consumato la settimana scorsa?" seguita da "E rispetto alla settimana prima?" | Interpreta la settimana rispetto all'ultima data disponibile, dichiara l'intervallo usato e, nel follow-up, riusa il contesto e confronta le due settimane |

## Limiti noti

- I dati sono sintetici e riguardano un solo impianto e una sola famiglia.
- I valori mancanti sono ricostruiti con la media oraria: va bene per brevi interruzioni, meno per buchi lunghi. I timestamp duplicati sono contati nel report ma non rimossi (nei dati generati non ci sono).
- Nell'app i dati caricati sono condivisi tra le sessioni e la memoria dell'agente è in RAM: adatto a una demo con un utente alla volta e si perde al riavvio del server.
- Le risposte dipendono dal modello e dalla quota disponibile nel piano gratuito di Gemini.

## Problemi comuni

- **"Chiave API non trovata"**: controlla che `.env` sia nella stessa cartella di `app.py` e contenga `GOOGLE_API_KEY=...`.
- **Errore 429 o "problema tecnico" in chat**: quota o limite di richieste al minuto esauriti. Aspetta qualche minuto e riprova. I dettagli compaiono nel terminale.
- **Errore su `thinking_level`**: aggiorna la libreria con `pip install -U langchain-google-genai`.
- **"Colonna mancante" in sidebar**: i file sono nei campi sbagliati o non sono quelli generati dal notebook.
- **L'app non riflette le modifiche**: riesegui la cella `%%writefile app.py` e riavvia Streamlit.
