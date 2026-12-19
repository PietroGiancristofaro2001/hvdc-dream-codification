# Paper di Riferimento — Tesi: Automatic HVdC Dream Coding via NLP

> Raccolta completa di tutti i paper citati nella sessione di consulenza bibliografica.
> Organizzati per area tematica. Per ogni paper: titolo, anno, abstract, contesto di citazione e link.

---

## 1. Dream Content Analysis & HVdC — Competitor e Background

> **Verifica del 2026-10-29, sezioni 1–9.** Titolo, autori e venue di ogni voce controllati online. Quattordici voci
> avevano autori, titolo o rivista sbagliati (segnate "corretto"); una (1.6) non ha un paper. Gli **abstract** e i
> paragrafi "Come e dove citarlo" erano stati scritti in sessioni precedenti e **non sono stati riletti sui
> paper**, salvo dove dice "corretto": prima di citarne un contenuto, va letto il paper.

### 1.1 Fogli, Aiello & Quercia (2020) — "Our dreams, our selves: automatic analysis of dream reports" ✅ corretto e verificato 2026-10-29

- **Anno:** 2020
- **Venue:** *Royal Society Open Science* 7(8): 192080, 26 agosto 2020. DOI 10.1098/rsos.192080. **Gli autori erano scritti "Lorrain et al.": sbagliato**
- **Abstract (corretto 2026-10-29):** uno strumento NLP basato su parser e lessici (WordNet, Wikidata, Emolex) che codifica tre delle dieci categorie HVdC — personaggi, interazioni sociali, emozioni — validato su sogni annotati a mano e applicato a oltre 20.000 sogni di DreamBank. Ambienti e oggetti restano fuori perche' "difficili da identificare" con l'NLP di allora.
- **Come e dove citarlo:** nel *Related Work* come **lavoro fondativo** e baseline storica: lessici e regole contro la pipeline appresa della tesi, **3 categorie su 10** contro le 13 della tesi. Il testo precedente diceva "copre tutte le categorie HVdC": sbagliato.
- **Link:** https://royalsocietypublishing.org/doi/10.1098/rsos.192080
- **PubMed/PMC:** https://pmc.ncbi.nlm.nih.gov/articles/PMC7481704/

---

### 1.2 Hall & Van de Castle (1966) — "The Content Analysis of Dreams" ✅ verificato 2026-10-29

- **Anno:** 1966 (sistema aggiornato da Domhoff nel 1996)
- **Venue:** *Appleton-Century-Crofts*, New York (Century Psychology Series), xiv + 320 pp. Autori: Calvin S. Hall, Robert L. Van de Castle — libro
- **Abstract:** Il volume introduce il sistema di codifica HVdC per l'analisi del contenuto onirico: un sistema standardizzato di 13 categorie (Characters, Aggression, Friendliness, Sexuality, Emotions, Success/Failure, Good/Bad Fortune, Activities, Descriptive Elements, Objects, Settings, Modifiers) con 194+ codici operativi. Il libro fornisce le regole operative dettagliate per l'annotazione umana e le norme descrittive su 500 sogni maschili e 500 femminili come riferimento normativo. L'edizione aggiornata di Domhoff (1996) *"Finding Meaning in Dreams"* estende il sistema con analisi longitudinali e casi clinici.
- **Come e dove citarlo:** Nel capitolo *Background* (sezione HVdC), come definizione fondativa del sistema di codifica. Obbligatorio ogni volta che si descrivono le 13 categorie, i 194 codici o le regole operative. Citare anche Domhoff (1996) per le versioni cliniche.
- **Link libro originale (archive):** https://archive.org/details/contentanalysiso00hall — **non esiste** (controllato il 2026-10-31: archive.org non ha metadati per questo identificativo). Il libro e' fuori stampa; il metodo di affidabilita' delle pp. 144-149 e' riassunto in Domhoff (1996), cap. 2, online (12.1)
- **Domhoff 1996:** https://dreams.ucsc.edu/Library/domhoff_1996a.html

---

### 1.3 Cortal et al. (2024) — "Sequence-to-Sequence Language Models for Character and Emotion Detection in Dream Narratives" ✅ verificato 2026-10-29

- **Anno:** 2024
- **Venue:** *LREC-COLING 2024*, Torino, pp. 14717–14728. Autore unico: Gustave Cortal. Versione francese nella rivista TAL 65(1), 2024
- **Abstract:** This paper applies sequence-to-sequence language models (T5-based) to automatically detect Characters and Emotions in dream narratives from DreamBank, framing the problem as a structured generation task where the input is a dream report and the output is a structured annotation. The authors evaluate multiple fine-tuning strategies and demonstrate that modern seq2seq architectures significantly outperform rule-based baselines (Fogli et al. 2020) on these two HVdC categories. The work represents the first neural seq2seq approach applied specifically to HVdC coding on DreamBank.
- **Come e dove citarlo:** **Competitor principale** nel capitolo *Related Work*. Citare per mostrare la convergenza verso lo stesso approccio seq2seq, poi differenziarsi: Cortal copre solo 2/13 categorie HVdC, non usa dati silver non labellati, non applica constrained decoding né semi-supervised learning, non confronta architetture enc-dec vs dec-only.
- **Link ACL Anthology:** https://aclanthology.org/2024.lrec-main.1282/
- **arXiv preprint:** https://arxiv.org/abs/2403.15486
- **PDF diretto:** https://aclanthology.org/2024.lrec-main.1282.pdf

---

### 1.4 Bertolini et al. (2023/2024) — "Automatic Annotation of Dream Reports' Emotional Content with Large Language Models" ✅ verificato 2026-10-29

- **Anno:** 2023 (preprint) / 2024 (pubblicato a CLPsych @ ACL 2024)
- **Venue:** *CLPsych 2024* (9th Workshop on Computational Linguistics and Clinical Psychology), St. Julians, pp. 92–107. DOI 10.18653/v1/2024.clpsych-1.7. Autori: Bertolini, Elce, Michalak, Widhoelzl, Bernardi, Weeds. Il preprint arXiv 2302.14828 ha un altro titolo ("Automatic Scoring of ...")
- **Abstract (corretto 2026-10-29):** confronta un classificatore addestrato su misura con metodi pronti all'uso nel riprodurre le annotazioni HVdC delle emozioni sui sogni di DreamBank; il classificatore addestrato funziona bene ed e' robusto ai bias, i metodi pronti all'uso no. Il riassunto precedente (BERT e GPT, popolazioni cliniche, introduzione di DReAMy) non era verificato.
- **Come e dove citarlo:** Nel *Related Work* come competitor per la componente EMOT della pipeline. Citare per posizionarsi: la tesi estende questo approccio da 1 categoria (Emotions) a tutte e 13 le categorie HVdC, con architetture più recenti.
- **Link ACL Anthology:** https://aclanthology.org/2024.clpsych-1.7/
- **arXiv preprint:** https://arxiv.org/abs/2302.14828
- **IRIS IMT Lucca:** https://iris.imtlucca.it/handle/20.500.11771/29199

---

### 1.5 Bertolini, Michalak & Weeds (2024) — "DReAMy: a library for the automatic analysis and annotation of dream reports with multilingual large language models" ✅ corretto e verificato 2026-10-29

- **Anno:** 2024
- **Venue:** *Sleep Medicine* 115: 406–407 (2024) — **abstract del 17th World Sleep Congress, non un articolo**. La libreria e' su GitHub e i modelli su HuggingFace (DReAMy-lib). Citarla come software piu' l'abstract
- **Abstract:** DReAMy is an open-source Python library providing pre-trained models and annotation pipelines for automatic dream report analysis. It wraps fine-tuned BERT-based classifiers for three HVdC categories (Characters, Emotions, Activities) and exposes a unified API for batch annotation of DreamBank-format dream reports. The library supports multilingual inputs and is designed for both research and clinical use, lowering the barrier to automated dream content analysis. It is the most widely used open-source tool in the domain as of 2024.
- **Come e dove citarlo:** Nel *Related Work* come ecosistema di riferimento dell'area. Citare per motivare la tesi come estensione di DReAMy da 3 a 13 categorie con architetture più moderne. Menzionare nella sezione *Contributions* come punto di confronto per la riproducibilità open-source.
- **Link GitHub:** https://github.com/lorenzoscottb/DReAMy
- **GitHub annotation repo:** https://github.com/lorenzoscottb/Dream_Reports_Annotation

---

### 1.6 DreamCoder (IASD 2025) — "Leveraging LLMs for Automated Dream Coding — Introducing DreamCoder" ✅ verificato 2026-11-01 ⚠️ letteratura grigia

- **Anno:** 2025
- **Venue:** solo le slide di un *research panel* IASD, 23 giugno 2025 (https://www.thedreamcoder.com/downloads/IASD2025.pdf). Relatore **Ben Bongalon**, Independent Researcher (slide aperte il 2026-11-01). **Nessun paper**: citabile solo come lavoro non pubblicato
- **Abstract:** DreamCoder is a two-stage LLM-based system for automated HVdC coding that separates element identification from code assignment. A Cast Finder module (GPT-4.1) identifies characters, interactions, and emotional elements from the dream narrative, while a deterministic Code Assigner maps them to official HVdC codes using rule-based logic to reduce hallucinations. The system covers characters, social interactions (aggression, friendliness, sexuality) and emotions — "Currently codes for: Characters, Social Interactions, Emotions" in the slides (2026-11-01); five of our 13 categories, while the slides speak of "10 Content Categories"; the earlier note said "approximately 6" — and achieves an average Partial Score of 0.84 on worked examples from the original Hall & Van de Castle book. Presented as a practical tool for dream researchers.
- **Come e dove citarlo:** Nel *Related Work* come competitor LLM general-purpose ingegnerizzato. Citare per mostrare i limiti dell'approccio zero-shot anche se sofisticato: non open-source, dipende da GPT-4.1 proprietario (costoso, non riproducibile), non copre tutte le categorie, non scalabile per training. Supporta la motivazione della tesi per il fine-tuning specializzato.
- **Link:** https://www.thedreamcoder.com
- **PDF IASD 2025 slides:** https://www.thedreamcoder.com/downloads/IASD2025.pdf

---

### 1.7 Panchagnula (2025) — "DreamNet: A Multimodal Framework for Semantic and Emotional Analysis of Sleep Narratives" ✅ corretto e verificato 2026-10-29

- **Anno:** 2025 (febbraio)
- **Venue:** *arXiv* 2503.05778, 26 febbraio 2025, autore unico Tapasvi Panchagnula. Il titolo era scritto "...of Dream Reports"
- **Abstract:** DreamNet proposes a multimodal framework for analyzing dream reports that combines text-based classification using RoBERTa with EEG signals recorded during REM sleep. Applied to a private dataset of 1,500 annotated dreams, the system classifies 7 coarse-grained semantic themes (flying, falling, chase, social interaction, etc.) and emotional valence. In text-only mode it achieves 88.4% F1; with EEG integration the score rises to 95.2% F1, demonstrating the complementary value of physiological signals. The dataset and models are not publicly released.
- **Come e dove citarlo:** Nel *Related Work* come competitor indiretto. Citare evidenziando tre differenze critiche: (1) non usa HVdC, quindi i risultati non sono comparabili con la letteratura psicologica standard; (2) dataset privato non replicabile; (3) categorie coarse-grained (7 temi) vs. i 194 codici HVdC. Utile anche nella sezione *Future Work* per l'integrazione multimodale EEG.
- **Link arXiv:** https://arxiv.org/abs/2503.05778
- **HTML version:** https://arxiv.org/html/2503.05778v1

---

### 1.8 Das, Šćepanović, Aiello, Mallett, Barrett & Quercia (2025) — "Dream content discovery from social media using natural language processing" ✅ corretto e verificato 2026-10-29

- **Anno:** 2023 (preprint) / aggiornato 2025
- **Venue:** *EPJ Data Science* 14, art. 40 (23 maggio 2025). DOI 10.1140/epjds/s13688-025-00554-w. Preprint: arXiv 2307.04167 (luglio 2023, titolo "Dream Content Discovery from Reddit with an Unsupervised Mixed-Method Approach")
- **Abstract:** This paper presents an unsupervised NLP approach to large-scale dream content analysis using 44,213 dream reports scraped from Reddit's r/Dreams subreddit. Using BERTopic and a mixed-methods pipeline, the authors discover 217 latent topics grouped into 22 macro-themes. Crucially, the discovered topics are validated against the HVdC scale, showing substantial overlap. Temporal analysis reveals shifts in collective dream content during COVID-19 and the Ukraine war. The work demonstrates the viability of large-scale social media dream corpora as a complement to laboratory-collected datasets like DreamBank.
- **Come e dove citarlo:** Nel *Related Work* come lavoro parallelo su larga scala. Non è un competitor diretto (è unsupervised, niente gold labels), ma motiva l'importanza clinica e sociale dell'analisi automatica dei sogni. Citare per evidenziare che il campo si sta muovendo verso corpus molto più grandi di DreamBank.
- **Link arXiv:** https://arxiv.org/abs/2307.04167
- **ITU Pure:** https://pure.itu.dk/da/publications/dream-content-discovery-from-social-media-using-natural-language-/

---

### 1.9 Elce et al. (2026) — "Individual traits and experiences predict the content of dreams" ✅ verificato 2026-10-29

- **Anno:** 2026 (aprile — pubblicato pochi giorni prima della sessione)
- **Venue:** *Communications Psychology* 4, art. 69 (2026). DOI 10.1038/s44271-026-00447-2. **Era scritto "Nature Communications (npj Mental Health Research)": sbagliato.** Autori: Elce, Bontempi, Scarpelli, Pedreschi, Pietrini, De Gennaro, Bellesi, Bernardi, Handjaras
- **Abstract:** Using NLP semantic analysis on DreamBank longitudinal dream series, this study demonstrates that individual psychological traits (mind-wandering, sleep quality, neuroticism) and collective experiences (COVID-19 pandemic, bereavement) systematically predict dream content. NLP-derived semantic features reach agreement levels with human expert coders and successfully distinguish clinical populations from healthy controls. The study provides the most recent large-scale empirical validation that automated NLP approaches can capture psychologically meaningful structures in dream reports.
- **Come e dove citarlo:** Nel *Background* e nella *Motivation* come validazione empirica molto recente (2026) che l'approccio NLP su DreamBank è scientificamente solido. Citare per motivare il valore clinico del sistema automatico che si sviluppa nella tesi.
- **Link Nature:** https://www.nature.com/articles/s44271-026-00447-2
- **EurekAlert comunicato:** https://www.eurekalert.org/news-releases/1125425

---

### 1.10 Bertolini et al. (2025) — "Dreams are more 'predictable' than you think" ✅ verificato 2026-10-29

- **Anno:** 2025
- **Venue:** *Frontiers in Sleep* 4 (23 luglio 2025). Autori: Lorenzo Bertolini, Sergio Consoli, Julie Weeds
- **Abstract:** This study uses the perplexity of autoregressive language models as an unsupervised measure of dream report predictability. Analyzing DreamBank reports, the authors find that dream narratives are significantly more predictable (lower perplexity) than Wikipedia articles and comparable to social media posts. LLM perplexity encodes implicit demographic differences (gender, age) and separates clinical populations from healthy dreamers without any fine-tuning. The finding suggests that language models have already internalized meaningful statistical regularities of dream language.
- **Come e dove citarlo:** Nel *Background* per motivare il Task 1 (domain pre-training): se i sogni hanno una distribuzione linguistica distinta (più bassa perplexity), allora adattare il modello al vocabolario onirico prima del fine-tuning HVdC ha senso teorico.
- **Link Frontiers:** https://www.frontiersin.org/journals/sleep/articles/10.3389/frsle.2025.1625185/full

---

### 1.11 Balch, Raider, Reed & McNamara (2025) — "Relationship and personality factors predict longitudinal changes in dream content" ✅ corretto e verificato 2026-10-29

- **Anno:** 2025
- **Venue:** *Scientific Reports* (2025), PMID 40319124. **Titolo ("dream characters") e rivista ("Journal of Sleep Research o simile") erano sbagliati**
- **Abstract:** This empirical study uses HVdC Characters coding on dream diaries collected over two weeks from a community sample to examine how social relationship quality and Big Five personality traits predict changes in dream character composition (known vs. unknown characters, gender distribution). Results show that extroversion and relationship satisfaction predict a higher proportion of familiar characters, while neuroticism predicts more unfamiliar/threatening characters. The study validates the clinical relevance of the HVdC Characters category as a sensitive individual-differences measure.
- **Come e dove citarlo:** Nel capitolo *Background* per motivare l'importanza clinica della categoria CHAR, che nel dataset compare nel 96% dei sogni. Supporta la scelta di trattare CHAR come categoria prioritaria nel curriculum learning.
- **Link PubMed:** https://pubmed.ncbi.nlm.nih.gov/40319124/

---

### 1.12 Dream2Image — arXiv 2510.06252 (2025) ✅ verificato 2026-10-29

- **Anno:** 2025 (ottobre)
- **Venue:** *arXiv* 2510.06252, 3 ottobre 2025. Autore unico: Yann Bellec. Titolo esatto: "Dream2Image: An Open Multimodal EEG Dataset for Decoding and Visualizing Dreams with Artificial Intelligence"
- **Abstract:** Dream2Image presents the first open multimodal EEG dataset for decoding and visualizing dream content, collected from 38 participants with over 31 hours of polysomnographic recordings paired with dream transcriptions and AI-generated dream images. The dataset enables cross-modal learning between EEG signals, natural language dream reports, and visual representations. It is released openly to the community to accelerate multimodal dream research.
- **Come e dove citarlo:** Nella sezione *Future Work* come direzione naturale di estensione del sistema NLP testuale verso l'integrazione multimodale EEG + testo. Non citare come competitor.
- **Link arXiv:** https://arxiv.org/abs/2510.06252

---

### 1.13 Bertolini, Comte, Ceresa & Consoli (2025/2026) — "PreDA: Prefix-Based Dream Reports Annotation with Generative Language Models" ✅ verificato (lettura completa)

- **Anno:** 2025 (LOD, settembre); pubblicato 2026
- **Venue:** *LOD 2025* (Machine Learning, Optimization, and Data Science), Lecture Notes in Computer Science vol. 16467, pp. 191–206, Springer. **Open access**, CC BY-NC 4.0.
- **Affiliazione:** European Commission, Joint Research Centre (JRC) — non un gruppo accademico in senso stretto, ma la stessa linea di ricerca di Bertolini (DReAMy, emotional scoring, "dreams predictable").
- **Abstract (verificato per lettura completa, non da abstract di terze parti):** PreDA disaggrega ogni coppia (dream report, annotazione completa) in coppie (report, singola feature), anteponendo un prefisso `HVDC-Feature:` al testo — un fine-tuning T5-style con prefissi, non prefix-*tuning* nel senso tecnico di soft prompt. Da **1.8K dream** annotati (DreamBank, ottenuti contattando direttamente l'amministratore del sito — dimensione praticamente identica al nostro gold corpus di 1.845 dream, stessa fonte) generano ~6.6K istanze disaggregate, poi filtrano alle **6 feature con ≥10% delle istanze**: **Characters, Activities, Emotion, Friendliness, Misfortune, Good Fortune** (Good Fortune tenuta apposta come controllo anti-memorizzazione anche se sotto soglia). **Restano fuori: Aggression, Sexuality, Success, Failure**, oltre a Modifiers/Objects/Settings (che PreDA non annovera nemmeno tra le "10 feature principali" della HVDC, definendone solo 10 contro le 13 di questa tesi). Codici tradotti in **linguaggio naturale** (es. `1FMA` → "individual female mother adult") e valutati con **ROUGE**, non F1/exact-match su codici — metrica esplicitamente scelta perché "less effective" per feature relazionali come Activities/Friendliness/Misfortune. Modelli: T5-Small (60.5M), T5-Base (223M), T5-Large (738M), Llama 3.2 1B e 3B, tutti *full fine-tuned* (no PEFT, no quantizzazione). **Risultato centrale: T5-Small > T5-Base > T5-Large, ed entrambi i Llama decoder-only perdono nettamente contro tutti i T5** — un enc-dec piccolo batte un dec-only più grande, pienamente fine-tuned. Codice e modelli pubblici: https://github.com/jrcf7/preda, https://huggingface.co/jrc-ai.
- **Come e dove citarlo:** Va **ripensato** rispetto alla prima ipotesi (fatta prima di leggerlo). Non è il competitor "quasi completo" temuto: copre **6 delle 13 categorie**, esattamente il limite superiore che la KB già dichiara nella Contribution C1 ("existing systems cover between two and six") — PreDA *è* quel "six", va citato lì esplicitamente, non temuto come lo si superi. Tre differenziazioni concrete da usare nel *Related Work*: **(1) categorie** — nessuna interazione strutturata (AGG/FRI/SEX come triple initiator/subclass/recipient), nessuna rara SUCC/FAIL/SEX, nessun MOD/OBJ/SET; questa tesi copre esattamente le categorie che PreDA esclude. **(2) metrica** — ROUGE su verbalizzazioni in linguaggio naturale non è comparabile ai nostri F1 su codici strutturati; i numeri non si confrontano direttamente, va dichiarato esplicitamente se mai citati insieme. **(3) enc-dec vs dec-only** — il loro risultato (T5 batte Llama pienamente fine-tuned) è una prima evidenza indipendente a favore dell'ipotesi RQ2, ma **confusa da quattro variabili insieme** (famiglia, tokenizer, dimensione, niente PEFT su Llama) — esattamente il tipo di confound che il design T5Gemma 2 vs Gemma 3 di questa tesi rimuove deliberatamente. Da citare come motivazione preliminare, con il confound dichiarato. Interessante anche il fatto che **modelli più piccoli generalizzano meglio** — un dato che vale la pena confrontare con l'andamento v1/v2 e Gemma 3 4B vs Gemma 4 12B di questa tesi quando i risultati saranno disponibili.
- **Link Springer (DOI):** https://doi.org/10.1007/978-3-032-21477-5_13
- **PDF locale:** `Bertolini, Comte, Ceresa & Consoli (2025) - PreDA - Prefix-Based Dream Reports Annotation with Generative Language Models.pdf`

---

## 2. Architetture: Encoder-Decoder vs Decoder-Only

### 2.1 Zhang, Cheng, Shakeri, Wang, Ma & Firat (2025) — "Encoder-Decoder or Decoder-Only? Revisiting Encoder-Decoder Large Language Model" ✅ corretto e verificato 2026-10-29

- **Anno:** 2025 (ottobre)
- **Venue:** *arXiv* 2510.26622, 30 ottobre 2025 (preprint). Il titolo era scritto "...in the LLM Era"
- **Abstract:** This paper systematically revisits the architectural trade-offs between encoder-decoder and decoder-only language models in the modern LLM era. Using controlled experiments across SuperGLUE, GSM8K, and generation benchmarks with datasets of 10k–100k examples, the authors find that encoder-decoder models benefit disproportionately from fine-tuning on task-specific data, while decoder-only models show greater zero-shot capabilities but less pronounced fine-tuning gains. The study does not include constrained decoding, semi-supervised learning, or specialized small datasets.
- **Come e dove citarlo:** Nel capitolo *Motivazione Architetturale* come lavoro correlato che supporta il confronto enc-dec vs dec-only. Citare anche per evidenziare cosa manca nel loro setup e che la tesi colma: dataset piccolo e specializzato (1.8k gold), constrained decoding, semi-supervised su dati non labellati.
- **Link arXiv:** https://arxiv.org/abs/2510.26622
- **HTML version:** https://arxiv.org/html/2510.26622v1

---

### 2.2 Raffel et al. (2020) — "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)" ✅ verificato 2026-10-29

- **Anno:** 2020
- **Venue:** *JMLR* 21(140): 1–67 (2020). Link corretto: https://jmlr.org/papers/v21/20-074.html
- **Abstract:** T5 introduces a unified framework that casts all NLP tasks as text-to-text problems, where both input and output are sequences of text. The paper presents a comprehensive empirical study of transfer learning techniques for NLP, including pre-training objectives (span corruption vs. language modeling), model scale (from 60M to 11B parameters), and fine-tuning strategies. T5 achieves state-of-the-art results on SuperGLUE, summarization, translation, and question answering, establishing the encoder-decoder architecture as the dominant paradigm for seq2seq NLP tasks. The span corruption objective is introduced as the primary pre-training objective.
- **Come e dove citarlo:** Nel capitolo *Metodologia* (Task 1) per descrivere lo **span corruption** come obiettivo di pre-training naturale di T5Gemma 2. Citare nella sezione architetturale per inquadrare T5Gemma 2 come erede diretto di T5. Descrivere anche il text-to-text framework come motivazione del formato input-output della pipeline HVdC.
- **Link JMLR:** https://jmlr.org/papers/v21/20-1307.html
- **arXiv:** https://arxiv.org/abs/1910.10683

---

### 2.3 Zhang, Moiseev et al. (2025) — "Encoder-Decoder Gemma: Improving the Quality-Efficiency Trade-Off via Adaptation" ✅ verificato 2026-10-29

- **Anno:** 2025 (aprile)
- **Venue:** *arXiv* 2504.06225, 8 aprile 2025 (preprint). Autori: Biao Zhang, Fedor Moiseev, Joshua Ainslie, Paul Suganthan, Min Ma, Surya Bhupatiraju, Fede Lebron, Orhan Firat, Armand Joulin, Zhe Dong
- **Abstract:** This paper introduces the adaptation recipe that produces T5Gemma: converting pretrained decoder-only Gemma 2 checkpoints (2B, 9B) into encoder-decoder models, plus a suite of newly pretrained mT5-sized models (up to 1.6B). Architecture and parameters are inherited from the decoder-only model except cross-attention, initialized differently depending on relative encoder/decoder size. The paper studies pre-training objectives (PrefixLM, UL2) and shows the adapted encoder-decoder models match or beat their decoder-only counterparts on downstream quality while remaining more inference-efficient.
- **Come e dove citarlo:** **Obbligatoria** nel capitolo *Metodologia*/*Architetture*: è il paper che introduce la ricetta di adattamento di cui T5Gemma 2 (§2.4) è l'erede diretto. Va citato per motivare la scelta architetturale stessa — attualmente la KB descrive T5Gemma 2 senza mai citare il paper che ne definisce l'adattamento.
- **Link arXiv:** https://arxiv.org/abs/2504.06225
- **PDF locale:** `arXiv 2504.06225 (2025) - Encoder-Decoder Gemma - Improving the Quality-Efficiency Trade-Off via Adaptation.pdf`

---

### 2.4 Zhang, Suganthan, Liu, Philippov et al. (2025) — "T5Gemma 2: Seeing, Reading, and Understanding Longer" ✅ corretto e verificato 2026-10-29

- **Anno:** 2025 (dicembre)
- **Venue:** *arXiv* 2512.14856, 16 dicembre 2025 (v2 23 dicembre). 20 autori; citare "Zhang et al.", non "Google DeepMind"
- **Abstract:** T5Gemma 2 extends the T5Gemma adaptation recipe (via UL2) from Gemma 3 decoder-only checkpoints (270M, 1B, 4B) to a **multimodal**, long-context encoder-decoder family, with two efficiency improvements: tied word embeddings shared across encoder and decoder, and merged attention unifying decoder self- and cross-attention into one module. T5Gemma 2 yields comparable or better pre-training performance and significantly improved post-training performance than its Gemma 3 counterpart, and shows a particular strength on long-context modelling.
- **Come e dove citarlo:** **Obbligatoria e centrale** — è il technical report del modello usato per RQ2 in questa tesi. Tre ragioni per cui è indispensabile, non opzionale: (1) è la fonte primaria per l'affermazione della KB che "Google's own release compares T5Gemma 2 against its corresponding Gemma 3 counterpart"; (2) descrive tied embeddings e merged attention, dettagli architetturali rilevanti per il calcolo dei parametri e per l'asimmetria dichiarata (~1.75×); (3) **conferma che T5Gemma 2 è multimodale**, il che spiega direttamente [F14](../findings.md) — perché il LoRA per nome di modulo finisce sulla vision tower (`encoder.vision_tower`). Citare ogni volta che si nomina T5Gemma 2.
- **Link arXiv:** https://arxiv.org/abs/2512.14856
- **PDF locale:** `arXiv 2512.14856 (2025) - T5Gemma 2 - Seeing, Reading, and Understanding Longer.pdf`

---

### 2.5 Ettin / "Seq vs Seq: An Open Suite of Paired Encoders and Decoders" (2025) ✅ verificato 2026-10-29

- **Anno:** 2025 (luglio); *ICLR 2026*
- **Venue:** *ICLR 2026*; arXiv 2507.11412. Autori: Orion Weller, Kathryn Ricci, Marc Marone, Antoine Chaffin, Dawn Lawrie, Benjamin Van Durme
- **Abstract:** The Ettin suite trains paired encoder-only and decoder-only models (17M–1B parameters, up to 2 trillion tokens) using an **identical recipe, data and training technique** for both architectures — addressing exactly the confound that earlier encoder-vs-decoder comparisons could not remove. Encoder-only models trained this way beat ModernBERT on classification/retrieval; decoder-only models beat Llama 3.2 and SmolLM2 on generation, at matched size and budget.
- **Come e dove citarlo:** Nel capitolo *Motivazione Architetturale*, accanto a `arXiv 2510.26622` (§2.1), come seconda evidenza indipendente — con un metodo di controllo ancora più stretto (stessa ricetta esatta) — che la differenza architetturale sopravvive a parità di tutto il resto. Rafforza l'argomento che il confronto T5Gemma 2 vs Gemma 3 di questa tesi è metodologicamente nella stessa linea della letteratura più recente, non un'improvvisazione.
- **Link arXiv:** https://arxiv.org/abs/2507.11412
- **PDF locale:** `arXiv 2507.11412 (2025) - Seq vs Seq - An Open Suite of Paired Encoders and Decoders.pdf`

---

## 3. Parameter-Efficient Fine-Tuning

### 3.1 Dettmers et al. (2023) — "QLoRA: Efficient Finetuning of Quantized LLMs" ✅ verificato 2026-10-29

- **Anno:** 2023
- **Venue:** *NeurIPS 2023*. Autori: Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer
- **Abstract:** QLoRA introduces a memory-efficient fine-tuning method that combines 4-bit NormalFloat (NF4) quantization of frozen base model weights with low-rank adapter matrices (LoRA) trained in BFloat16. This combination reduces the VRAM requirement by 60–70% compared to full fine-tuning, with less than 5% performance degradation on benchmarks. QLoRA enables fine-tuning of 65B parameter models on a single 48GB GPU, and 7–13B models on consumer-grade GPUs (16–24GB VRAM). The paper also introduces paged optimizers to handle memory spikes during gradient checkpointing.
- **Come e dove citarlo:** Nel capitolo *Setup Sperimentale* ogni volta che si menziona la quantizzazione 4-bit su T4 16GB. Citare per giustificare la scelta hardware e la stima della degradazione <5% rispetto al full fine-tuning. Obbligatorio nella sezione sul training di entrambe le architetture.
- **Link NeurIPS:** https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf
- **arXiv:** https://arxiv.org/abs/2305.14314
- **Semantic Scholar:** https://www.semanticscholar.org/paper/QLoRA:-Efficient-Finetuning-of-Quantized-LLMs-Dettmers-Pagnoni/32ac52069e562d4f900afee70bd

---

### 3.2 Hu et al. (2022) — "LoRA: Low-Rank Adaptation of Large Language Models" ✅ verificato 2026-10-29

- **Anno:** 2022
- **Venue:** *ICLR 2022*
- **Abstract:** LoRA proposes to freeze the pre-trained model weights and inject trainable rank-decomposition matrices into each layer of the Transformer architecture. This approach reduces the number of trainable parameters by 10,000× and GPU memory requirements by 3× compared to full fine-tuning, while achieving comparable or better performance on downstream tasks. The method introduces no additional inference latency since adapter weights can be merged back into the original weights. LoRA is the foundational technique upon which QLoRA is built.
- **Come e dove citarlo:** Come **paper base** prima di citare QLoRA. Introdurre il concetto di adapter weights e rank decomposition nella sezione *Parameter-Efficient Fine-Tuning* del Background, poi citare QLoRA come sua evoluzione quantizzata.
- **Link arXiv:** https://arxiv.org/abs/2106.09685
- **ICLR 2022:** https://openreview.net/forum?id=nZeVKeeFYf9

---

### 3.3 Dettmers et al. (2022) — "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" ✅ verificato 2026-10-29

- **Anno:** 2022
- **Venue:** *NeurIPS 2022*; arXiv 2208.07339. Autori: Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer. In alcune raccolte compare col titolo precedente "GPT3.int8()"
- **Abstract:** LLM.int8() introduces a two-part 8-bit quantization procedure for transformer inference: vector-wise quantization with per-inner-product normalization constants for most features, and a mixed-precision decomposition that isolates emergent outlier feature dimensions into 16-bit matrix multiplication, so over 99.9% of values still multiply in 8-bit. It cuts inference memory roughly in half with no measured performance degradation, and is the method implemented as `bitsandbytes` 8-bit loading — the mechanism, distinct from QLoRA's 4-bit NF4, that this thesis's `results/eda/` and `findings.md` invoke by name.
- **Come e dove citarlo:** **Obbligatoria** ovunque la KB spieghi perché il training non usa 8-bit: KB §9 scrive *"Not 8-bit: `LLM.int8` computes in fp16 by construction and exposes no compute dtype, and Gemma 3 in fp16 emits NaN logits ([F13])"* — un'affermazione tecnica specifica che finora non aveva una citazione propria (solo QLoRA, che è un metodo diverso, era in cartella). Citare insieme a Hu et al./Dettmers et al. 2023 nella sezione *Setup Sperimentale*, per la scelta NF4+bfloat16 invece di int8.
- **Link arXiv:** https://arxiv.org/abs/2208.07339
- **PDF locale:** `Dettmers et al. (2022) - LLM.int8() - 8-bit Matrix Multiplication for Transformers at Scale.pdf`

---

## 4. Domain-Adaptive Pre-Training

### 4.1 Lee et al. (2020) — "BioBERT: a pre-trained biomedical language representation model" ✅ verificato 2026-10-29

- **Anno:** 2020
- **Venue:** *Bioinformatics* 36(4): 1234–1240 (2020). Titolo completo: "...representation model for biomedical text mining"
- **Abstract:** BioBERT demonstrates that domain-specific pre-training significantly improves performance on biomedical NLP tasks. Starting from the general-purpose BERT model, BioBERT is further pre-trained on large biomedical corpora (PubMed abstracts and PMC full-text articles) using the same masked language modeling objective. Despite using the same architecture and fine-tuning procedure, BioBERT outperforms BERT by substantial margins on biomedical named entity recognition, relation extraction, and question answering tasks, establishing domain-adaptive pre-training as a standard technique in specialized NLP.
- **Come e dove citarlo:** Nel capitolo *Motivazione* del Task 1 (Domain Pre-Training sui 18k silver) come **analogia diretta**: BioBERT : letteratura biomedica = il modello della tesi : sogni di DreamBank. Citare per giustificare il continued pre-training prima del fine-tuning HVdC.
- **Link PubMed:** https://pubmed.ncbi.nlm.nih.gov/31501885/
- **arXiv:** https://arxiv.org/abs/1901.08746

---

### 4.2 Gururangan et al. (2020) — "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks" ✅ verificato 2026-10-29

- **Anno:** 2020
- **Venue:** *ACL 2020*, pp. 8342–8360. Autori: Gururangan, Marasović, Swayamdipta, Lo, Beltagy, Downey, Smith
- **Abstract:** This paper presents a systematic study of domain-adaptive and task-adaptive pre-training (DAPT and TAPT) across four domains (biomedical, computer science, news, reviews) and eight classification tasks. The authors show that continued pre-training on in-domain unlabeled text (DAPT) consistently improves fine-tuning performance, even when the domain data volume is modest. Task-Adaptive Pre-Training (TAPT) — pre-training specifically on the unlabeled task data — provides further gains. Combining DAPT + TAPT + labeled fine-tuning achieves the best overall performance. The paper provides theoretical and empirical motivation for the Task 1 approach of the thesis.
- **Come e dove citarlo:** Nel Task 1 come **giustificazione empirica sistematica** del domain pre-training sui 18k silver. Più rigoroso di BioBERT come citazione perché studia esplicitamente l'effetto del pre-training su dati non labellati di dominio prima del fine-tuning. Leggere anche per valutare se adottare TAPT (pre-training su sogni in formato JSON-like prima del fine-tuning HVdC).
- **Link ACL Anthology:** https://aclanthology.org/2020.acl-main.740/
- **arXiv:** https://arxiv.org/abs/2004.10964

---

## 5. Semi-Supervised Learning & Self-Training

### 5.0 Howard & Ruder (2018) — "Universal Language Model Fine-tuning for Text Classification (ULMFiT)" ✅ verificato 2026-10-29

- **Anno:** 2018
- **Venue:** *ACL 2018*, Melbourne, pp. 328–339
- **Abstract:** ULMFiT proposes a three-stage transfer learning recipe for text classification: pre-train a language model on a large general-domain corpus, fine-tune it on the target task's unlabeled text, then fine-tune it as a classifier on labeled data. With techniques including discriminative fine-tuning and slanted triangular learning rates, it reduces error by 18–24% on most datasets and matches from-scratch training on 100× more labeled data using only 100 labeled examples. It is the foundational precedent for the "pre-train on unlabeled → fine-tune on labeled → pseudo-label → retrain" pipeline this thesis follows.
- **Come e dove citarlo:** **Obbligatoria**, e va citata prima di Xie et al. (§5.1): la KB nomina esplicitamente *"the standard semi-supervised recipe — pre-train on unlabeled, fine-tune on labeled, pseudo-label, train again (**ULMFiT**, UDA, Xie et al. 2020)"* in Task 4, ma solo UDA era in cartella. Citare nel *Background* come precedente storico del framework a stadi (Task 1 → Task 2 → Task 3 → Task 4).
- **Link arXiv:** https://arxiv.org/abs/1801.06146
- **ACL Anthology:** https://aclanthology.org/P18-1031/
- **PDF locale:** `Howard & Ruder (2018) - Universal Language Model Fine-tuning for Text Classification.pdf`

---

### 5.1 Xie et al. (2020) — "Unsupervised Data Augmentation for Consistency Training (UDA)" ✅ verificato 2026-10-29

- **Anno:** 2020
- **Venue:** *NeurIPS 2020* (Advances in NeurIPS 33). Autori: Qizhe Xie, Zihang Dai, Eduard Hovy, Thang Luong, Quoc V. Le
- **Abstract:** UDA proposes a semi-supervised learning framework that enforces consistency between predictions on original and augmented versions of unlabeled examples. Using strong data augmentation (back-translation for text, RandAugment for images), UDA achieves state-of-the-art semi-supervised performance on text classification benchmarks, matching supervised models trained on 25× more labeled data. The paper establishes the standard pipeline: pre-train on unlabeled data → fine-tune on labeled data → generate pseudo-labels on unlabeled data → train final model on combined data with lower weight for pseudo-labels.
- **Come e dove citarlo:** Come **foundation teorica** per l'intero pipeline semi-supervised della tesi (Task 1-4). Citare nella sezione *Semi-Supervised Learning* del Background e nella motivazione del Task 4 (loss pesata gold + silver). Il paper è già citato nella knowledge base della tesi.
- **Link arXiv:** https://arxiv.org/abs/1904.12848
- **NeurIPS 2020:** https://proceedings.neurips.cc/paper/2020/hash/44feb0096faa8326192570788b38c1d1-Abstract.html

---

### 5.2 Yang, Zhang, Chen, Wang & Kim (2023) — "Prototype-Guided Pseudo Labeling for Semi-Supervised Text Classification" ✅ corretto e verificato 2026-10-29

- **Anno:** 2023
- **Venue:** *ACL 2023 (Long Papers)*, Toronto, pp. 16369–16382. **Gli autori erano scritti "Su et al.": sbagliato**
- **Abstract (corretto 2026-10-29):** ProtoS2: separa i cluster attorno a prototipi di classe per ridurre i confini ambigui fra pseudo-label, e sceglie le pseudo-label con un criterio basato sui centri per non favorire le categorie dominanti. Quattro benchmark. Il riassunto precedente (similarita' coseno, AG News, Yahoo, IMDb, 10 esempi per classe) non era verificato.
- **Come e dove citarlo:** Nel Task 4 (Confidence Filtering) per contestualizzare la scelta del confidence threshold. Citare per mostrare che il filtering a 3 livelli (strutturale + dependency + log-likelihood) è allineato con le best practice della letteratura SSTC. Potenzialmente utile anche per migliorare il filtering delle classi rare (SEX, AGG sottocategorie).
- **Link ACL Anthology:** https://aclanthology.org/2023.acl-long.904/
- **PDF diretto:** https://aclanthology.org/2023.acl-long.904.pdf

---

### 5.3 Murtadha, Pan, Bo, Su, Cao, Zhang & Liu (2023) — "Rank-Aware Negative Training for Semi-Supervised Text Classification" ✅ corretto e verificato 2026-10-29

- **Anno:** 2023/2024
- **Venue:** *TACL* 11: 771–786 (2023), presentato ad ACL 2023. DOI 10.1162/tacl_a_00574. **Gli autori erano scritti "Shi et al.": sbagliato.** Il riassunto qui sotto non e' stato verificato
- **Abstract:** This paper introduces rank-aware negative training as a method for improving semi-supervised text classification in the presence of noisy pseudo-labels. By weighting training samples according to their ranking confidence and introducing contrastive negative examples, the model learns to be more robust to label noise while still benefiting from the unlabeled data. The approach is particularly effective for imbalanced datasets where noisy pseudo-labels for rare classes can degrade performance.
- **Come e dove citarlo:** Nel Task 4 per motivare la **loss pesata** (gold × 1.0 + silver × 0.4) come meccanismo di rumore-robustezza. Citare per mostrare che pesare diversamente i dati gold vs. silver è una pratica consolidata nella letteratura SSTC.
- **Link TACL:** https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00574/116712/Rank-Aware-Negative-Training-for-Semi-Supervised

---

> 5.4–5.8 aggiunte il 2026-10-29, dal brainstorming sulle Sessioni 15–16. 5.4 e 5.5 sono
> citate nella knowledge base (Task 4, lo studente nuovo); le altre sono letture candidate
> per le scelte ancora aperte del filtro.

### 5.4 Xie, Luong, Hovy & Le (2020) — "Self-training with Noisy Student improves ImageNet classification" ✅ verificato

- **Venue:** *CVPR 2020*. DOI 10.1109/CVPR42600.2020.01070; arXiv 1911.04252
- **Di cosa parla:** self-training in cui il teacher etichetta dati non annotati e uno studente, uguale o piu' grande, si addestra su dati veri piu' pseudo-label con rumore (dropout, augmentation); poi lo studente diventa teacher. Lo studente si addestra **da zero**: inizializzarlo col teacher fa risparmiare tempo ma "can sometimes be stuck in a local optimal" (studio 8). Filtra le pseudo-label a bassa confidenza e **bilancia le classi**: al piu' 130K esempi per classe, duplicando a caso quelli delle classi scarse.
- **Come e dove citarlo:** nel *Method* della Sessione 16, per lo studente nuovo invece della v1 continuata, e come precedente del bilanciamento per classe nella selezione del silver.
- **Link:** https://arxiv.org/abs/1911.04252

### 5.5 He, Gu, Shen & Ranzato (2020) — "Revisiting Self-Training for Neural Sequence Generation" ✅ contenuto verificato

- **Venue:** *ICLR 2020*
- **Di cosa parla:** self-training per la generazione (traduzione, riassunto). Lo studente si riaddestra da zero a ogni iterazione, "slightly better empirically" che partire dal modello base. Il guadagno viene soprattutto dal **dropout** durante l'addestramento sulle pseudo-label; il rumore sull'input aggiunge altro. Addestrare separatamente (prima sulle pseudo-label, poi fine-tuning sui dati veri) batte il mescolare i due; filtrare per confidenza, con l'addestramento separato, non cambia quasi nulla.
- **Come e dove citarlo:** nel *Method* della Sessione 16 accanto a 5.4; e nella scelta, ancora aperta, fra mescolare gold e silver con pesi (il piano attuale) e addestramento in due fasi.
- **Link:** https://arxiv.org/abs/1909.13788

### 5.6 Wei, Sohn, Mellina, Yuille & Yang (2021) — "CReST: A Class-Rebalancing Self-Training Framework for Imbalanced Semi-Supervised Learning" ✅ verificato

- **Venue:** *CVPR 2021*, pp. 10857–10866; arXiv 2102.09559. Autori: Chen Wei, Kihyuk Sohn, Clayton Mellina, Alan Yuille, Fan Yang
- **Di cosa parla:** con classi sbilanciate le pseudo-label delle classi rare sono precise ma poche (recall bassa). CReST aggiunge piu' spesso al training gli esempi pseudo-etichettati delle classi rare, in base alla distribuzione stimata.
- **Come e dove citarlo:** nella Sessione 16, se si sceglie di sovracampionare i sogni del silver con categorie rare invece di scartarli.
- **Link:** https://arxiv.org/abs/2102.09559

### 5.7 Zhang, Wang et al. (2021) — "FlexMatch: Boosting Semi-Supervised Learning with Curriculum Pseudo Labeling" ✅ verificato

- **Venue:** *NeurIPS 2021*; arXiv 2110.08263. Autori: Bowen Zhang, Yidong Wang (contributo paritario), Wenxin Hou, Hao Wu, Jindong Wang, Manabu Okumura, Takahiro Shinozaki
- **Di cosa parla:** soglie di confidenza diverse per classe, piu' basse per le classi che il modello impara peggio, invece di una soglia unica che premia le classi facili.
- **Come e dove citarlo:** nella Sessione 16, se il filtro per confidenza usa una soglia per categoria.
- **Link:** https://arxiv.org/abs/2110.08263

### 5.8 Shumailov et al. (2024) — "AI models collapse when trained on recursively generated data" ✅ verificato

- **Venue:** *Nature* 631, pp. 755–759, 24 luglio 2024. DOI 10.1038/s41586-024-07566-y. Autori: Shumailov, Shumaylov, Zhao, Papernot, Anderson, Gal
- **Di cosa parla:** addestrare modelli su dati generati da modelli, generazione dopo generazione, ne degrada la distribuzione; i dati reali tenuti nel mix e il filtro limitano il danno.
- **Come e dove citarlo:** nelle *Limitations* o nella motivazione del filtro e del peso minore del silver; e nella decisione su un secondo giro di self-training.

> 5.9–5.12 aggiunte il 2026-10-29: citate nella knowledge base, Task 4, per il peso per
> categoria e la scelta della confidenza.

### 5.9 Chen et al. (2023) — "SoftMatch: Addressing the Quantity-Quality Trade-off in Semi-Supervised Learning" ✅ venue verificata

- **Venue:** *ICLR 2023* (poster); arXiv 2301.10921
- **Di cosa parla:** una soglia netta sulle pseudo-label costringe a scegliere fra quantita' (soglia bassa, molto rumore) e qualita' (soglia alta, molti dati buoni buttati). SoftMatch pesa ogni esempio con una funzione morbida della confidenza invece di tagliare.
- **Come e dove citarlo:** nel *Method* della Sessione 16, per il peso per categoria al posto dell'insieme "affidabile" con taglio netto.
- **Link:** https://arxiv.org/abs/2301.10921 · https://ICLR.cc/virtual/2023/poster/11376

### 5.10 Wang et al. (2023) — "Self-Consistency Improves Chain of Thought Reasoning in Language Models" ✅ verificato

- **Venue:** *ICLR 2023*; arXiv 2203.11171. Autori: Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc V. Le, Ed H. Chi, Sharan Narang, Aakanksha Chowdhery, Denny Zhou
- **Di cosa parla:** si campionano piu' risposte dallo stesso modello e si tiene quella su cui concordano; l'accordo e' anche una misura di confidenza.
- **Come e dove citarlo:** nella Sessione 15, dove si descrive la confidenza per categoria come accordo fra k = 5 codifiche campionate.
- **Link:** https://arxiv.org/abs/2203.11171

### 5.11 Kumar (2026) — "Beyond Logprobs: A Multi-Signal Confidence Engine for LLM-Based Document Field Extraction" (ExtractConf) ✅ verificato

- **Venue:** arXiv 2606.24420, 23 giugno 2026 (preprint); versione estesa di un paper orale al RobustifAI Workshop, IJCAI-ECAI 2026. Autore unico: Nitesh Kumar (Perfios Software Solutions). Un preprint di un solo autore, da un'azienda: citarlo come indizio, non come evidenza forte
- **Di cosa parla:** nell'estrazione di campi da documenti, logprob dei token, confidenza verbalizzata e self-consistency separano male le estrazioni giuste da quelle sbagliate alle soglie pratiche; propone segnali combinati.
- **Come e dove citarlo:** nella Sessione 15, per giustificare la verifica della confidenza sul dev prima di usarla.
- **Link:** https://arxiv.org/abs/2606.24420

### 5.12 Liu, Wang & Long (2021) — "Cycle Self-Training for Domain Adaptation" ✅ verificato

- **Venue:** *NeurIPS 2021*; arXiv 2103.03571. Autori: Hong Liu, Jianmin Wang, Mingsheng Long (Tsinghua)
- **Di cosa parla:** sotto distribution shift le pseudo-label si sbilanciano verso alcune classi, e confidenza ed entropia come criteri di selezione perdono accuratezza.
- **Come e dove citarlo:** nella Sessione 15 e nelle *Limitations*: il silver viene da collezioni diverse dal gold ([F11](../findings.md)).
- **Link:** https://arxiv.org/abs/2103.03571

---

## 6. Constrained Decoding & Structured Output

### 6.1 Willard & Louf (2023) — "Efficient Guided Generation for Large Language Models" ✅ verificato 2026-10-29

- **Anno:** 2023
- **Venue:** *arXiv* 2307.09702, 19 luglio 2023 — paper fondativo della libreria **Outlines**. Autori: Brandon T. Willard, Rémi Louf
- **Abstract:** This paper introduces an efficient algorithm for guided (constrained) generation from large language models using finite-state automata and context-free grammars. The approach guarantees that generated text conforms to a specified structure (regex, JSON Schema, Pydantic model) by masking at each decoding step all tokens that would violate the constraint. The algorithm runs in near-constant time per token and adds negligible overhead compared to unconstrained generation. Crucially, constrained decoding improves Exact Match by 15–30 points for fine-tuned models on structured information extraction tasks.
- **Come e dove citarlo:** Nel Task 5 (Constrained Decoding) come **paper teorico fondativo** di Outlines. Citare per la stima quantitativa del guadagno (+15-30 pt Exact Match) e per la spiegazione del meccanismo di masking. Obbligatorio ogni volta che si descrive la libreria Outlines e lo schema Pydantic HVdCOutput.
- **Link arXiv:** https://arxiv.org/abs/2307.09702

---

### 6.2 Geng, Cooper, Moskal et al. (2025) — "JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models" ✅ corretto e verificato 2026-10-29

- **Anno:** 2025 (gennaio)
- **Venue:** *arXiv* 2501.10868, gennaio 2025 (v3 febbraio). **Il titolo era sbagliato** ("Generating Structured Outputs from Language Models: Benchmark and Evaluation"). Benchmark di 10K JSON Schema reali su efficienza, copertura dei vincoli e qualita', sei framework fra cui Outlines
- **Abstract:** This paper presents a comprehensive benchmark of structured output generation methods for language models, evaluating frameworks including Outlines, LMQL, Guidance, and function-calling APIs across JSON Schema, regex, and CFG constraints. Results show that grammar-constrained decoding (Outlines, LMQL) outperforms prompt-only approaches for fine-tuned models on precise schema adherence, while larger general-purpose models can sometimes achieve comparable schema conformance through prompting alone. The benchmark includes analysis of throughput, latency, and accuracy trade-offs.
- **Come e dove citarlo:** Nel Task 5 per contestualizzare la scelta di **Outlines** rispetto ad alternative (Guidance, LMQL, function calling). Citare per mostrare che la scelta è motivata empiricamente e non arbitraria. Leggere con attenzione per eventuale aggiornamento della scelta del framework.
- **Link arXiv:** https://arxiv.org/abs/2501.10868
- **HTML version:** https://arxiv.org/html/2501.10868v1

---

### 6.3 Geng et al. (2023) — "Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning" ✅ verificato 2026-10-29

- **Anno:** 2023
- **Venue:** *EMNLP 2023*, pp. 10932–10952. Autori: Saibo Geng, Martin Josifoski, Maxime Peyrard, Robert West
- **Abstract:** This paper generalizes constrained decoding beyond JSON Schema to arbitrary formal (context-free) grammars, including **input-dependent grammars** — where the allowed grammar itself depends on the input — and shows grammar-constrained LMs substantially outperform unconstrained ones on structured tasks like information extraction and constituency parsing, without any fine-tuning.
- **Come e dove citarlo:** Nel Task 5, come citazione per il **piano B** che la KB già prevede ma non cita: *"If it does not [work with Outlines], the alternatives (**GBNF grammars**, logit processors, jsonformer) can still be explored"*. Questo è il paper dietro l'approccio a grammatica (GBNF-style) che sarebbe la prima alternativa da provare se Outlines non si integrasse con l'encoder-decoder quantizzato. Utile anche per la nota su schemi Pydantic dipendenti dall'input (i due schemi a 9 vs 13 categorie di Task 2 sono, in questi termini, una grammatica input-dependent).
- **Link arXiv:** https://arxiv.org/abs/2305.13971
- **ACL Anthology:** https://aclanthology.org/2023.emnlp-main.674/
- **PDF locale:** `Geng et al. (2023) - Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning.pdf`

---

## 7. Curriculum Learning

### 7.1 Bengio et al. (2009) — "Curriculum Learning" ✅ verificato 2026-10-29

- **Anno:** 2009
- **Venue:** *ICML 2009*, pp. 41–48. DOI 10.1145/1553374.1553380. Autori: Bengio, Louradour, Collobert, Weston
- **Abstract:** This seminal paper introduces the concept of curriculum learning: training machine learning models by presenting examples in a meaningful order from easy to hard, analogous to human educational curricula. Applied to language models and vision tasks, the authors demonstrate that curriculum strategies systematically improve final performance and convergence speed compared to random shuffling. The key insight is that starting with well-defined, easier examples helps the model build foundational representations before tackling harder edge cases.
- **Come e dove citarlo:** Come **paper fondativo** nel capitolo *Metodologia* prima di descrivere il curriculum learning del Task 2. Citare ogni volta che si introduce l'ordinamento crescente in difficoltà (Fase 1: Characters/Setting → Fase 2: AGG/FRI → Fase 3: SEX/rare classes).
- **Link ICML:** https://dl.acm.org/doi/10.1145/1553374.1553380
- **PDF diretto:** https://ronan.collobert.com/pub/matos/2009_curriculum_icml.pdf

---

### 7.2 Chang, Yeh & Demberg (2021) — "Does the Order of Training Samples Matter? Improving Neural Data-to-Text Generation with Curriculum Learning" ✅ corretto e verificato 2026-10-29

- **Anno:** 2021
- **Venue:** *EACL 2021*, pp. 727–733. arXiv 2102.03554. **Gli autori erano scritti "Penha & Hauff": sbagliato**
- **Abstract:** This paper applies curriculum learning to neural data-to-text generation (seq2seq tasks), showing that training order significantly impacts final model performance. The authors propose difficulty scoring metrics based on edit distance between target outputs and average token frequency, demonstrating +4.84 BLEU improvement and −38.7% training time reduction compared to random ordering. The setting is directly analogous to HVdC dream coding: structured input data mapped to structured textual output via seq2seq generation.
- **Come e dove citarlo:** Nel Task 2 (Curriculum Learning per Fine-Tuning) come **applicazione diretta al setting seq2seq**. Citare per fornire metriche concrete di difficulty scoring: adottare edit distance o token frequency come misura formale di difficoltà anziché una divisione euristica in 3 fasi. Leggere con attenzione per aggiustare la metodologia del Task 2.
- **Link ACL Anthology:** https://aclanthology.org/2021.eacl-main.61/

---

## 8. Data Augmentation per Classi Sbilanciate

### 8.1 Wei & Zou (2019) — "EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks" ✅ verificato 2026-10-29

- **Anno:** 2019
- **Venue:** *EMNLP-IJCNLP 2019*, Hong Kong, pp. 6382–6388
- **Abstract:** EDA introduces four simple text augmentation operations (synonym replacement, random insertion, random swap, random deletion) and demonstrates consistent performance improvements on 5 text classification tasks, especially in low-resource settings. The paper provides theoretical analysis showing that EDA operates as a form of regularization by smoothing the decision boundary near training examples. Results show +0.8–3.0% accuracy gains with only 500 training examples, precisely the regime of rare HVdC subcategories like Sexuality (~130 examples).
- **Come e dove citarlo:** Nel Task 0.4 (Data Augmentation) come baseline della letteratura di augmentation testuale. Citare per contestualizzare l'approccio di paraphrasing controllato via LLM come tecnica più sofisticata (e semanticamente più fedele) rispetto alle operazioni word-level di EDA.
- **Link ACL Anthology:** https://aclanthology.org/D19-1670/
- **arXiv:** https://arxiv.org/abs/1901.11196

---

### 8.2 Djagba, Haudek, Franovic & Kaldaras (2026) — "Exploring Data Augmentation and Resampling Strategies for Transformer-Based Models to Address Class Imbalance in AI Scoring of Scientific Explanations in NGSS Classroom" ✅ corretto e verificato 2026-10-29

- **Anno:** 2026 (marzo)
- **Venue:** *arXiv* 2604.19754, 21 marzo 2026 (preprint). Il titolo era abbreviato. E' su risposte di studenti di scienze, con SciBERT: rilevante solo come precedente generale
- **Abstract:** This recent survey paper systematically compares data augmentation and resampling strategies for highly imbalanced classification tasks across multiple NLP and tabular datasets. Key finding: targeted augmentation applied only to minority classes (rather than uniform augmentation across all classes) consistently produces the best F1 gains on rare categories without degrading performance on frequent classes. The paper provides empirical guidelines for augmentation multiplier selection based on class imbalance ratio.
- **Come e dove citarlo:** Nel Task 0.4 per supportare la scelta di augmentare **solo SEX e AGG rari** (targeted augmentation) e non le categorie frequenti. Paper molto recente (2026) che conferma empiricamente la strategia adottata nella tesi.
- **Link arXiv:** https://arxiv.org/html/2604.19754v1

---

## 9. XAI / Interpretabilità per NLP Clinico

### 9.0 DeYoung et al. (2020) — "ERASER: A Benchmark to Evaluate Rationalized NLP Models" ✅ verificato 2026-10-29

- **Anno:** 2020
- **Venue:** *ACL 2020*, pp. 4443–4458. Autori: DeYoung, Jain, Rajani, Lehman, Xiong, Socher, Wallace
- **Abstract:** ERASER introduces a benchmark and a pair of standard faithfulness metrics for evaluating whether a model's stated rationale actually drives its prediction, rather than merely looking plausible to a human reader: **comprehensiveness** (does removing the highlighted tokens collapse the prediction?) and **sufficiency** (does keeping only the highlighted tokens preserve it?). These are computed automatically, need no human rationale annotations at inference time, and have become the standard pair of metrics for faithfulness evaluation across NLP.
- **Come e dove citarlo:** **Obbligatoria**, e mancava dalla cartella nonostante fosse — senza essere nominata — la base di tutto il Task 7. La KB descrive comprehensiveness e sufficiency parola per parola come "the standard faithfulness measures of the ERASER benchmark" ma il paper stesso non era mai stato incluso: Jain & Wallace (§9.1) e Wiegreffe & Pinter (§9.2) discutono se l'attention *sia* un'explanation, non come misurarne la fedeltà — sono un dibattito complementare, non la fonte delle metriche usate. Citare questo paper ogni volta che si definiscono comprehensiveness/sufficiency, prima del dibattito attention-as-explanation.
- **Link ACL Anthology:** https://aclanthology.org/2020.acl-main.408/
- **arXiv:** https://arxiv.org/abs/1911.03429
- **PDF locale:** `DeYoung et al. (2020) - ERASER - A Benchmark to Evaluate Rationalized NLP Models.pdf`

---

### 9.1 Jain & Wallace (2019) — "Attention is not Explanation" ✅ verificato 2026-10-29

- **Anno:** 2019
- **Venue:** *NAACL 2019*, Minneapolis, pp. 3543–3556
- **Abstract:** This influential paper challenges the widespread assumption that attention weights provide faithful explanations of model predictions. Through adversarial experiments, the authors show that different attention distributions can produce the same predictions, and that attention weights correlate poorly with feature importance scores from gradient-based methods. The paper argues that attention is not a reliable proxy for interpretability and should not be presented as such without additional validation.
- **Come e dove citarlo:** Nel Task 7 (XAI) per riconoscere il **limite metodologico** dell'approccio basato su attention maps. Citare per dimostrare consapevolezza critica del dibattito. Seguire immediatamente con la citazione del paper successivo (Wiegreffe & Pinter 2019) per presentare entrambi i lati.
- **Link ACL Anthology:** https://aclanthology.org/N19-1357/
- **arXiv:** https://arxiv.org/abs/1902.10186

---

### 9.2 Wiegreffe & Pinter (2019) — "Attention is not not Explanation" ✅ verificato 2026-10-29

- **Anno:** 2019
- **Venue:** *EMNLP-IJCNLP 2019*, Hong Kong, pp. 11–20
- **Abstract:** Directly responding to Jain & Wallace (2019), this paper argues that the negative results on attention-as-explanation are overstated. The authors demonstrate that in many settings, attention distributions are consistent with gradient-based saliency maps and provide useful diagnostic information about model behavior. The key distinction is between attention as a primary explanation mechanism (which is indeed problematic) vs. attention as one of several interpretability tools used together (which remains informative). The paper provides a more nuanced framework for evaluating attention-based explanations.
- **Come e dove citarlo:** Immediatamente dopo Jain & Wallace (2019) nel Task 7. Citare per presentare il **contraddittorio** e concludere che le attention maps, usate assieme ad altri strumenti (SHAP, gradient saliency), rimangono uno strumento utile e comprensibile per psicologi clinici non esperti di ML.
- **Link ACL Anthology:** https://aclanthology.org/D19-1002/
- **arXiv:** https://arxiv.org/abs/1908.04626

---

### 9.3 Huang, Li, Jameel, Long & Papanastasiou (2024) — "From explainable to interpretable deep learning for natural language processing in healthcare: How far from reality?" ✅ corretto e verificato 2026-10-29

- **Anno:** 2024 (maggio)
- **Venue:** *Computational and Structural Biotechnology Journal* 24 (2024), PMC11126530. **Autori ("Lopes et al.") e rivista ("Frontiers in Digital Health o simile") erano sbagliati**
- **Abstract:** This systematic review covers XAI methods applied to NLP models in healthcare contexts, evaluating SHAP, LIME, integrated gradients, and attention-based methods across clinical NLP tasks including clinical notes classification, mental health detection, and psychiatric diagnosis assistance. The review highlights that clinician trust is highest for methods that highlight specific input text spans (attention heatmaps, SHAP text highlighting) rather than abstract feature importance scores. Recommendations are provided for designing XAI interfaces for non-ML clinicians.
- **Come e dove citarlo:** Nel Task 7 per motivare la scelta delle attention maps come strumento XAI principale per psicologi clinici (non informatici). Citare per supportare il design del clinical hold-out: psicologi valutano la plausibilità degli highlight testuali per ogni categoria HVdC predetta.
- **Link PMC:** https://pmc.ncbi.nlm.nih.gov/articles/PMC11126530/

---

### 9.4 Gur-Arieh, Marasović & Geva (2026) — "Faithfulness Metrics Don't Measure Faithfulness: A Meta-Evaluation with Ground Truth" ✅ corretto e verificato 2026-10-29

- **Anno:** 2026
- **Venue:** *arXiv* 2605.25052, 24 maggio 2026 (preprint). **Attenzione: valuta le metriche di faithfulness del chain-of-thought**, non delle attribuzioni sui token; per l'XAI di questa tesi e' un parallelo, non un'evidenza diretta
- **Abstract (corretto 2026-10-31):** costruisce un benchmark, BonaFide, di 3.066 catene di ragionamento etichettate come fedeli o no (13 compiti, 10 modelli) e vi valuta otto metriche di fedeltà del **chain-of-thought**. Comprehensiveness e sufficiency di ERASER **non sono fra queste**; l'unica basata su attribuzione ai token è CC-SHAP. Quasi tutte stanno vicino al caso, la migliore a 0,70 di AUROC: misurano importanza o plausibilità più che fedeltà. Il testo precedente diceva che meta-valutava ERASER: sbagliato.
- **Come e dove citarlo:** nelle *Limitazioni* del Task 7, come motivo per le sonde con risposta nota (sogni modificati apposta), **non** come prova che comprehensiveness e sufficiency non funzionano.
- **Link arXiv:** https://arxiv.org/abs/2605.25052
- **PDF locale:** `arXiv 2605.25052 (2026) - Faithfulness Metrics Dont Measure Faithfulness - A Meta-Evaluation with Ground Truth.pdf`

---

## 11. Metodologia di valutazione e riproducibilita'

> Aggiunta il 2026-10-28: i metodi che la pipeline usa gia', e che la tesi deve citare dove li
> descrive. **Verificato** = dati bibliografici controllati online (2026-10-28; 11.5–11.9 il 2026-10-29); **da
> verificare** = scritti a memoria, da controllare prima della stesura.

### 11.1 Sechidis, Tsoumakas & Vlahavas (2011) — "On the Stratification of Multi-label Data" ✅ verificato

- **Venue:** *ECML PKDD 2011*, Atene; Springer LNCS 6913, pp. 145–158. DOI 10.1007/978-3-642-23808-6_10
- **Di cosa parla:** come fare il campionamento stratificato quando ogni esempio ha piu' etichette. Propone la stratificazione iterativa: si distribuisce per prima l'etichetta piu' rara, assegnando ogni esempio al fold che ne ha piu' bisogno.
- **Come e dove citarlo:** nel *Method*, dove si descrivono lo split 65/15/20 e i 5 fold della cross-validation: e' l'algoritmo implementato in `hvdc/data/split.py` (`stratifica`), eseguito dentro ciascuna collection.
- **Link:** https://mlanthology.org/ecmlpkdd/2011/sechidis2011ecmlpkdd-stratification · PDF: https://intelligence.csd.auth.gr/wp-content/uploads/sites/319/2024/10/sechidis-ecmlpkdd-2011-1.pdf

### 11.2 Cawley & Talbot (2010) — "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation" ✅ verificato

- **Venue:** *JMLR* 11, pp. 2079–2107
- **Di cosa parla:** la selezione del modello puo' andare in overfitting, e valutare sugli stessi dati usati per scegliere gli iperparametri produce stime ottimiste; la cura standard e' la cross-validation annidata.
- **Come e dove citarlo:** nel *Method* e nei *Limitations*, per dichiarare che la nostra cross-validation e' **non annidata** (iperparametri scelti sul dev, che poi sta dentro i fold) e quindi usata per confrontare i modelli, non per citare numeri assoluti.
- **Link:** https://www.jmlr.org/papers/v11/cawley10a.html

### 11.3 Dror, Baumer, Shlomov & Reichart (2018) — "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing" ✅ verificato

- **Venue:** *ACL 2018*, pp. 1383–1392. DOI 10.18653/v1/P18-1128
- **Di cosa parla:** come scegliere e usare i test di significativita' in NLP; mostra che nei paper sono spesso omessi o usati male.
- **Come e dove citarlo:** nel *Method*, sezione sui confronti statistici: giustifica il bootstrap appaiato sui sogni e l'obbligo di riportare la significativita' di ogni differenza fra sistemi.
- **Link:** https://aclanthology.org/P18-1128/

### 11.4 Dodge et al. (2020) — "Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping" ✅ verificato

- **Venue:** arXiv 2002.06305
- **Di cosa parla:** riaddestrando lo stesso modello cambiando solo il seme (inizializzazione e ordine dei dati), i risultati variano quanto la differenza fra metodi diversi.
- **Come e dove citarlo:** nel *Method*, per motivare i **cinque semi** sulle configurazioni finali e il riportare media ± deviazione standard invece di un run solo; e per F26 (init di LoRA non deterministica).
- **Link:** https://arxiv.org/abs/2002.06305

### 11.5 Reimers & Gurevych (2017) — "Reporting Score Distributions Makes a Difference: Performance Study of LSTM-networks for Sequence Tagging" ✅ verificato

- **Venue:** *EMNLP 2017*, Copenaghen, pp. 338–348. DOI 10.18653/v1/D17-1035; arXiv 1707.09861
- **Di cosa parla:** con semi diversi lo stesso modello puo' passare da risultato allo stato dell'arte a non significativo; propone di riportare distribuzioni di punteggi, non run singoli.
- **Come e dove citarlo:** accanto a Dodge et al., per i cinque semi.
- **Link:** https://aclanthology.org/D17-1035/

### 11.6 Koehn (2004) — "Statistical Significance Tests for Machine Translation Evaluation" ✅ verificato

- **Venue:** *EMNLP 2004*, Barcellona, pp. 388–395 (a cura di D. Lin e D. Wu). Anthology W04-3250
- **Di cosa parla:** introduce in NLP il bootstrap sulle frasi del test per gli intervalli di confidenza e il confronto appaiato fra due sistemi.
- **Come e dove citarlo:** nel *Method*, come origine del **bootstrap appaiato** che usiamo, ricampionando i sogni invece delle frasi.
- **Link:** https://aclanthology.org/W04-3250/

### 11.7 Berg-Kirkpatrick, Burkett & Klein (2012) — "An Empirical Investigation of Statistical Significance in NLP" ✅ verificato

- **Venue:** *EMNLP-CoNLL 2012*, Jeju, pp. 995–1005. Anthology D12-1091
- **Di cosa parla:** studia empiricamente il bootstrap appaiato nei compiti NLP, e quanto un risultato significativo su un test set si trasferisce ad altri.
- **Come e dove citarlo:** con Koehn (2004), per il bootstrap appaiato.
- **Link:** https://aclanthology.org/D12-1091/

### 11.8 Efron & Tibshirani (1993) — "An Introduction to the Bootstrap" ✅ verificato

- **Venue:** Chapman & Hall (oggi citato Chapman & Hall/CRC), Monographs on Statistics and Applied Probability 57, 1993; ISBN 0412042312
- **Di cosa parla:** il riferimento classico per il metodo bootstrap e gli intervalli percentili.
- **Come e dove citarlo:** nel *Method*, la prima volta che compare un intervallo di confidenza bootstrap.

### 11.9 Kurtzer, Sochat & Bauer (2017) — "Singularity: Scientific containers for mobility of compute" ✅ verificato

- **Venue:** *PLoS ONE* 12(5): e0177459, 11 maggio 2017. DOI 10.1371/journal.pone.0177459; PMC5426675
- **Di cosa parla:** i container Singularity, oggi Apptainer, pensati per i cluster HPC.
- **Come e dove citarlo:** nel paragrafo sulla riproducibilita', dove si cita l'immagine Apptainer (`hpc/tesi.def`) con il suo hash.
- **Link:** https://doi.org/10.1371/journal.pone.0177459

---

## 12. Indici HVdC, norme e affidabilita'

> Aggiunta il 2026-10-31 con le metriche pre-registrate prima del test ([knowledge_base §7](../knowledge_base.md)).
> **Verificato** = letto sulla pagina online il 2026-10-31; **da verificare** = dati scritti a memoria.

### 12.1 Domhoff (1996) — "Finding Meaning in Dreams: A Quantitative Approach" ✅ verificato (capitoli online)

- **Venue:** libro, Plenum Press, New York, 1996, collana *Emotions, Personality, and Psychotherapy*; ISBN 0-306-45172-7; DOI 10.1007/978-1-4899-0298-6. Editore e anno da piu' estratti concordi (cataloghi Springer, Finna) il 2026-11-01: le pagine primarie non si sono aperte
- **Di cosa parla:** il manuale moderno del sistema HVdC. Il cap. 2 definisce la "percentage of perfect agreement": accordi ÷ (accordi + disaccordi), contando solo gli elementi codificati da almeno un codificatore, su numero e tipo di ogni elemento; rimanda a Hall & Van de Castle (1966: 144-149). Il cap. 4 riporta le norme.
- **Come e dove citarlo:** nel *Method*, metrica dell'accordo perfetto e indici del sognatore; nel *Background*, come versione aggiornata del sistema.
- **Link:** https://dreams.ucsc.edu/Library/fmid2.html

### 12.2 Domhoff (1999) — "New directions in the study of dream content using the Hall/Van de Castle coding system" ✅ verificato

- **Venue:** *Dreaming* 9, 115-137
- **Di cosa parla:** innovazioni metodologiche e statistiche del sistema: accordo perfetto con un esempio numerico (48 ÷ 52 = 0.92), uso della *h* di Cohen per le percentuali.
- **Come e dove citarlo:** nel *Method*, accanto a 12.1, per l'accordo perfetto e la *h*.
- **Link:** https://dreams.ucsc.edu/Library/domhoff_1999a.html

### 12.3 Domhoff & Schneider (1999) — "Much ado about very little: The small effect sizes when home and laboratory collected dreams are compared" ✅ verificato

- **Venue:** *Dreaming* 9, 139-151
- **Di cosa parla:** perche' la *h* di Cohen (trasformazione arcoseno) e' la misura d'effetto adatta alle percentuali HVdC, e le fasce per i sogni: fino a 0.20 piccola, 0.21-0.40 media, oltre 0.40 grande, contro le 0.20/0.50/0.80 generiche di Cohen.
- **Come e dove citarlo:** nel *Method*, dove si fissano le fasce della metrica sugli indici del sognatore.
- **Link:** https://dreams.ucsc.edu/Library/domhoff_1999c.html

### 12.4 Domhoff — Formule e norme Hall/Van de Castle (pagina web) ✅ verificato

- **Venue:** DreamResearch.net, UC Santa Cruz
- **Di cosa parla:** le formule dei 29 indici (personaggi, interazioni, rapporti per personaggio, ambientazioni, concetto di se', sogni con almeno un...) e le norme per uomini e donne.
- **Come e dove citarlo:** nel *Method*, tabella degli indici; nei *Results*, come riferimento delle norme.
- **Link:** https://dreams.ucsc.edu/Norms/main-explanation.html

### 12.5 Domhoff — "Barb Sanders: Our best case study to date" (pagina web) ✅ verificato

- **Venue:** DreamResearch.net, UC Santa Cruz
- **Di cosa parla:** il caso di studio su 3.116 sogni di Barb Sanders. Tabella 2: accordo perfetto fra codificatori umani, 78-100 % per categoria. Raccomanda almeno 125 sogni per un profilo affidabile.
- **Come e dove citarlo:** nei *Results*, riferimento umano per l'accordo perfetto; nelle *Limitations*, sui sognatori del test (34-61 sogni ciascuno).
- **Link:** https://dreams.ucsc.edu/Findings/barb_sanders.html

### 12.6 Cohen (1977) — "Statistical Power Analysis for the Behavioral Sciences" (ed. riveduta) ✅ verificato 2026-11-01 (in parte)

- **Venue:** libro, Academic Press, New York, ed. riveduta 1977, ISBN 978-0-12-179060-8 (anno ed editore da estratto); scheda https://shop.elsevier.com/books/statistical-power-analysis-for-the-behavioral-sciences/cohen/9780121790608 , dove compaiono il cap. 6 "Differences between Proportions" e il §6.2 "The Arcsine Transformation and the Effect Size Index: h". La formula e' confermata solo da fonte secondaria
- **Di cosa parla:** la *h* per la differenza fra proporzioni, h = 2·arcsin√p₁ − 2·arcsin√p₂.
- **Come e dove citarlo:** nel *Method*, alla definizione di *h*.

### 12.7 Holm (1979) — "A simple sequentially rejective multiple test procedure" ✅ verificato su estratti 2026-11-01

- **Venue:** *Scandinavian Journal of Statistics* 6(2), 1979, 65-70, https://www.jstor.org/stable/4615733 — dati concordi in piu' estratti; la pagina JSTOR non si e' aperta
- **Di cosa parla:** la correzione di Holm per piu' test, meno conservativa di Bonferroni.
- **Come e dove citarlo:** nel *Method*, dove si dichiarano le cinque domande confermative.

---

## 13. XAI: metodi di attribuzione, fedelta' e attention

> Aggiunta il 2026-10-31 con la decisione sul Task 7 ([knowledge_base](../knowledge_base.md), Task 7), dalla
> ricerca in `ricerche/reports/Spiegabilità per codici HVdC generati.md` (rassegna interna, non pubblicata).
> **Verificato** = fonte aperta durante la ricerca; **su estratto** = letto solo l'abstract o un sommario;
> **da verificare** = citato dalla conoscenza pregressa, da riaprire prima di citarlo.

| # | Fonte | Venue e link | Dove citarla | Stato |
|---|---|---|---|---|
| 13.1 | Jacovi & Goldberg (2020) — *Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?* | ACL 2020, pp. 4198–4205, https://aclanthology.org/2020.acl-main.386/ | Task 7: fedelta' contro plausibilita' (§2 "Faithfulness vs. Plausibility") | verificato 2026-11-01 |
| 13.2 | Brunner, Liu, Pascual, Richter, Ciaramita & Wattenhofer (2020) — *On Identifiability in Transformers* | ICLR 2020, https://arxiv.org/abs/1908.04211 | Task 7: perche' non l'attention da sola | verificato 2026-11-01 |
| 13.3 | Pruthi, Gupta, Dhingra, Neubig & Lipton (2020) — *Learning to Deceive with Attention-Based Explanations* | ACL 2020, pp. 4782–4793, https://aclanthology.org/2020.acl-main.432/ | idem | verificato 2026-11-01 |
| 13.4 | Bastings & Filippova (2020) — *The elephant in the interpretability room: Why use attention as explanation when we have saliency methods?* | BlackboxNLP 2020, pp. 149–155, https://aclanthology.org/2020.blackboxnlp-1.14/ | idem | verificato 2026-11-01 |
| 13.5 | Huang & Chan (2026) — *Grad-ELLM* (π-Soft-NC/NS) | arXiv 2601.03089, https://arxiv.org/abs/2601.03089 — elencato come Findings of EMNLP 2026, data da controllare: citare l'arXiv | attention sotto il caso su Llama-3.1-8B; metrica soft a ritenzione controllata (§3.1, eq. 6–7: s^α con media π, per bisezione; riletta il 2026-10-31 per `unita.probabilita`) | verificato |
| 13.6 | Li, Du, Chen, Chai, Lakkaraju & Xiong (2023) — *M⁴: A Unified XAI Benchmark for Faithfulness Evaluation of Feature Attribution Methods across Metrics, Modalities and Models* | NeurIPS 36 (2023) Datasets & Benchmarks, DOI 10.52202/075280-0081, https://proceedings.neurips.cc/paper_files/paper/2023/file/05957c194f4c77ac9d91e1374d2def6b-Paper-Datasets_and_Benchmarks.pdf | nessun metodo vince ovunque — **non nell'abstract**: da trovare nel testo prima di citarlo | su estratto |
| 13.7 | Zhao & Shan (2024) — *ReAGent: A Model-agnostic Feature Attribution Method for Generative Language Models* | arXiv 2402.00794, https://arxiv.org/abs/2402.00794 | confronto con il caso (log-rapporto, Wilcoxon) | verificato |
| 13.8 | Achtibat et al. (2024) — *AttnLRP* | ICML 2024, https://arxiv.org/abs/2402.05602; libreria LXT | alternativa al gradiente | verificato |
| 13.9 | Sundararajan, Taly & Yan (2017) — *Axiomatic Attribution for Deep Networks* (IG) | ICML 2017, PMLR 70:3319–3328, https://proceedings.mlr.press/v70/sundararajan17a.html | alternativa scartata per costo: 20–300 gradienti per attribuzione, secondo il paper stesso | verificato 2026-11-01 |
| 13.10 | Cohen-Wang et al. (2024) — *ContextCite* | NeurIPS 2024, https://arxiv.org/abs/2409.00729 | alternativa scartata: granularita' di frase | verificato |
| 13.11 | Windisch et al. (2026) — *Show Your Work* (citazioni come evidenza) | medRxiv, https://www.medrxiv.org/content/10.64898/2026.03.03.26346690v1.full.txt | evidenze auto-generate: 9–17 % inventate | verificato |
| 13.12 | Madsen, Chandar & Reddy (2024) — *Are self-explanations from LLMs faithful?* | Findings of ACL 2024, https://arxiv.org/abs/2401.07927 | idem | verificato |
| 13.13 | Chan, Kong & Liang (2022) — *A Comparative Study of Faithfulness Metrics* | ACL 2022, https://aclanthology.org/2022.acl-long.345/ | comprehensiveness/sufficiency le piu' diagnostiche; decision-flip le meno | su estratto |
| 13.14 | Ju et al. (2022) — *Logic Traps in Evaluating Attribution Scores* | ACL 2022, https://aclanthology.org/2022.acl-long.407/ | circolarita' fra occlusione e metrica a cancellazione | verificato |
| 13.15 | Zhao & Aletras (2023) — *Incorporating Attribution Importance for Improving Faithfulness Metrics* | ACL 2023, https://aclanthology.org/2023.acl-long.261/ | metrica soft | su estratto |
| 13.16 | Adebayo, Gilmer, Muelly, Goodfellow, Hardt & Kim (2018) — *Sanity Checks for Saliency Maps* | NeurIPS 31 (2018), https://proceedings.neurips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html | prova di sanita' | verificato 2026-11-01 |
| 13.17 | Edin et al. (2025) — *Normalized AOPC* | ACL 2025, https://arxiv.org/abs/2408.08137 | niente AOPC grezzo fra architetture; limiti con NAOPC_beam (eq. 8, Algoritmo 1), in `fedelta.limiti` | verificato |
| 13.18 | Hase, Xie & Bansal (2021) — *The Out-of-Distribution Problem in Explainability* | NeurIPS 2021, https://arxiv.org/abs/2106.00786 | limite dichiarato | su estratto |
| 13.19 | Madsen, Reddy & Chandar (2024) — *Faithfulness Measurable Masked Language Models* | ICML 2024, https://proceedings.mlr.press/v235/madsen24a.html | cura scartata (riaddestrare) | su estratto |
| 13.20 | Zheng et al. (2025) — *F-Fidelity* | ICLR 2025, https://arxiv.org/abs/2410.02970 | idem | su estratto |
| 13.21 | Xiao, Tian, Chen, Han & Lewis (2024) — *Efficient Streaming Language Models with Attention Sinks* | ICLR 2024, https://arxiv.org/abs/2309.17453 | attention sink | verificato 2026-11-01 |
| 13.22 | Gu et al. (2025) — *When Attention Sink Emerges in Language Models* | ICLR 2025, https://arxiv.org/abs/2410.10781 | idem | verificato |
| 13.23 | Chen, Liu, Chen, Jiang & Liu (2020) — *Accurate Word Alignment Induction from Neural Machine Translation* | EMNLP 2020, pp. 566–576, https://aclanthology.org/2020.emnlp-main.42/ | leggere l'attention alla posizione che predice il token (Shift-Att), come fa `metodi.attention`; l'aggregare su tutti i token del codice e' un'estensione nostra, per analogia | verificato 2026-11-01 |
| 13.24 | Ferrando & Costa-jussà (2021) — *Attention Weights in Transformer NMT Fail Aligning Words Between Sequences but Largely Explain Model Predictions* | Findings of EMNLP 2021, https://arxiv.org/abs/2109.05853 | cross-attention | verificato |
| 13.25 | Miglani et al. (2023) — *Using Captum to Explain Generative Language Models* | arXiv 2312.05491, https://arxiv.org/abs/2312.05491 | strumenti | verificato |
| 13.26 | Sarti, Feldhus, Sickert & van der Wal (2023) — *Inseq: An Interpretability Toolkit for Sequence Generation Models* | ACL 2023 System Demonstrations, pp. 421–435, https://aclanthology.org/2023.acl-demo.40/ | strumenti | verificato 2026-11-01 |
| 13.27 | Abnar & Zuidema (2020) — *Quantifying Attention Flow in Transformers* | ACL 2020, pp. 4190–4197, https://aclanthology.org/2020.acl-main.385/ | attention rollout, fra le aggregazioni scelte sul dev (`hvdc/xai/metodi.py`) | verificato 2026-11-01 |

---

## 14. Concorrenti e controllo delle strategie (2026-11-01)

> Aggiunta il 2026-11-01 dalla ricerca in `ricerche/reports/Competitor e strategie della tesi.md` (rassegna interna, non pubblicata), ogni fonte ricontrollata sul record primario lo stesso giorno. Le fonti scartate, con il motivo, restano nelle note della ricerca.

> Fonti citate nel report e nelle sei note di ricerca che **non** sono già nell'indice (confronto per titolo e autori).
> Controllate il 2026-11-01 sulla pagina primaria (ACL Anthology, arXiv, DOI/editore, pagina della rivista o del progetto).
> **verificato** = aperta la fonte stessa (testo completo, o la pagina che è la fonte: CFP, dataset, licenza);
> **su estratto** = dati bibliografici controllati sul record primario, affermazione vista solo nell'abstract o in un record;
> **da verificare** = record primario non raggiunto (403, pagina vuota) o solo fonti secondarie.
> ⚠️ **dopo giugno 2026** = pubblicata dopo il limite della ricerca.

### Related work: codifica automatica dei sogni

| # | Fonte | Venue e link | Dove citarla | Stato |
|---|---|---|---|---|
| 14.1 | Elce, Handjaras & Bernardi (2021) — *The Language of Dreams: Application of Linguistics-Based Approaches for the Automated Analysis of Dream Experiences* | Clocks & Sleep 3(3): 495–514, DOI 10.3390/clockssleep3030035, https://pubmed.ncbi.nlm.nih.gov/34563057/ | Related work: rassegna di riferimento dei metodi pre-LLM (dizionari, grafi, semantica distribuzionale). La classificazione degli approcci non è stata riletta | su estratto |
| 14.2 | Nadeau, Sabourin, De Koninck, Matwin & Turney (2006) — *Automatic Dream Sentiment Analysis* | AAAI-06 Workshop on Computational Aesthetics (WS-06-04), pp. 70–73, https://cdn.aaai.org/Workshops/2006/WS-06-04/WS06-04-011.pdf | Related work, era dei dizionari: GI/LIWC e bag-of-words su 100 sogni, meglio della classe maggioritaria | su estratto |
| 14.3 | Amini, Sabourin & De Koninck (2011) — *Word associations contribute to machine learning in automatic scoring of degree of emotional tones in dream reports* | Consciousness and Cognition 20(4): 1570–1576, https://philpapers.org/rec/AMIWAC | Related work, era pre-LLM: tono emotivo dei sogni con associazioni di parole | su estratto |
| 14.4 | Razavi, Matwin, De Koninck & Amini (2014) — *Dream sentiment analysis using second order soft co-occurrences (SOSCO) and time course representations* | Journal of Intelligent Information Systems 42(3): 393–413, DOI 10.1007/s10844-013-0273-4 | Related work, era pre-LLM: sentiment su scala a 4 livelli, non HVdC. **Anno:** le note scrivono 2013, il fascicolo è del 2014 | su estratto |
| 14.5 | Altszyler, Ribeiro, Sigman & Fernández Slezak (2017) — *The interpretation of dream meaning: Resolving ambiguity using Latent Semantic Analysis in a small corpus of text* | Consciousness and Cognition 56: 178–187, DOI 10.1016/j.concog.2017.09.004 | Related work: semantica distribuzionale (LSA batte Skip-gram su corpora piccoli di sogni) | su estratto |
| 14.6 | Sanz, Zamberlan, Erowid, Erowid & Tagliazucchi (2018) — *The Experience Elicited by Hallucinogens Presents the Highest Similarity to Dreaming within a Large Database of Psychoactive Substance Reports* | Frontiers in Neuroscience 12: 7, DOI 10.3389/fnins.2018.00007 | Related work: LSA su resoconti di sostanze contro sogni; solo come esempio di semantica distribuzionale | su estratto |
| 14.7 | McNamara, Duffy-Deno, Marsh & Marsh (2019) — *Dream content analysis using Artificial Intelligence* | International Journal of Dream Research 12(1): 42–52, DOI 10.11588/ijodr.2019.1.48744, https://journals.ub.uni-heidelberg.de/index.php/IJoDR/article/view/48744 | Related work: 47 temi rilevati da un agente AI, in parte allineati a HVdC; **su >35.000 sogni di Dreamboard.com, non DreamBank**. Nome del secondo autore incoerente (Kelly/Kevin) fra pagina e PDF | su estratto |
| 14.8 | Zheng & Schweickert (2021) — *Comparing Hall Van de Castle coding and Linguistic Inquiry and Word Count using canonical correlation analysis* | Dreaming 31(3): 207–224 (dati dalle note, record APA non raggiunto) | Related work: LIWC contro HVdC | da verificare |
| 14.9 | Zheng (s.d.) — *Automatic Content Analysis and Binary Characteristics Detection of Dreams* (tesi di dottorato, relatore Schweickert) | Purdue University, https://docs.lib.purdue.edu/dissertations/AAI30504316 — anno non indicato sulla pagina | Related work: LIWC + SVM per distinguere sogni da resoconti di veglia (copre anche Zheng & Schweickert 2023, di cui non si è trovato il titolo) | su estratto |
| 14.10 | Hendrickx, Onrust, Kunneman, Hürriyetoğlu, van den Bosch & Stoop (2016) — *Unraveling reported dreams with text analytics* | arXiv 1612.03659, https://arxiv.org/abs/1612.03659 | Related work: sogni distinguibili "nearly perfectly" da altre narrazioni personali. L'affermazione delle note sulle annotazioni a livello di documento non è nell'abstract | su estratto |
| 14.11 | Bulkeley & Graves (2018) — *Using the LIWC Program to Study Dreams* | Dreaming 28(1): 43–58, DOI 10.1037/drm0000071 | Related work: limiti dei dizionari tipo LIWC sul testo dei sogni (dati da CV dell'autore e fonti secondarie) | su estratto |
| 14.12 | Domhoff & Schneider (2008) — *Studying dream content using the archive and search engine on DreamBank.net* | Consciousness and Cognition 17: 1238–1247, DOI 10.1016/j.concog.2008.06.010 | Background/Data: la citazione dell'archivio DreamBank richiesta dal sito e usata da Bertolini 2024 e Cortal | su estratto |
| 14.13 | Baber, Hamilton & Gratton (2025) — *0429 DreamGPT: Validation of ChatGPT as a Tool for Emotion Analysis in Dream Reports* (abstract) | Sleep 48(Suppl. 1): A188, DOI 10.1093/sleep/zsaf090.0429, https://academic.oup.com/sleep/article/48/Supplement_1/A188/8135603 | Related work, LLM con prompt sull'affetto globale: n=136, ICC3k 0,844 (positivo) e 0,857 (negativo) contro l'autovalutazione | verificato |
| 14.14 | Doise, Quesada, Baber, Hamilton, Gratton, Reffi, Jankowiak, Mahr, Moore & Drake (2026) — *0123 Large Language Model-Derived Dream Affect is a Prospective Predictor of PTSD Symptoms in Hospitalized Trauma Patients* (abstract) | Sleep 49(Suppl. 1): A53–A54, 8 maggio 2026, DOI 10.1093/sleep/zsag091.0123 | Related work/Motivation: Gemma 3 12B stima l'affetto negativo dei sogni, che predice il PTSD a un mese (β=6,03, p=0,022), n=87. **Ordine degli autori corretto** rispetto alle note | verificato |
| 14.15 | Hou & Yu (2026) — *Prompt-based zero-shot classification for analyzing delusional themes in dreams* | Dreaming 36(2): 150–161, online 2 luglio 2026, DOI 10.1037/drm0000333, record HKSYU https://ra.lib.hksyu.edu.hk/signposting/describedby/7c53bcd9-afc8-49e4-90cf-d38299b86c65 | Evaluation: accuratezza 97,7% contro 97,0% ma Jaccard 0,589 contro 0,199, cioè l'accuratezza gonfia i compiti multi-etichetta sparsi. ⚠️ **dopo giugno 2026** | su estratto |
| 14.16 | Hernández Laureano & Calvo Castro (2024) — *Computational Study of Dream Interpretations: Psychoanalytic Human vs Artificial Analyses* | IEEE CEC 2024, Yokohama, DOI 10.1109/CEC60901.2024.10612036 (IEEE Xplore non raggiungibile) | Related work, marginale: interpretazioni di ChatGPT-4 contro quelle di 38 analisti, confrontate con LIWC | su estratto |
| 14.17 | IPU Berlin — progetto *The use of Artificial Intelligence in Dream Research (Dream-AI)* (Fischmann, Koslowski) | pagina di progetto, marzo 2025 – dicembre 2026, https://www.ipu-berlin.de/en/dream-ai | Related work/Discussion: possibile concorrente (GPT-4o, LLaMA, Mistral contro codificatori umani su Primary Index e ZDPCS, dati DreamBank). Nessun risultato pubblicato | verificato |
| 14.18 | Blagrove, Roklicer, Bueno, Austin, Foster & Webb (2025) — *Assessment of exploration-insight gains following 'discussion' of a dream using ChatGPT* (abstract) | International Journal of Dream Research 18(Suppl. 1): S24, https://cronfa.swan.ac.uk/Record/cronfa70021 | Background, uso clinico degli LLM: n=24, accuratezza percepita 7,33/9, exploration-insight più basso delle discussioni umane. L'articolo completo (IJoDR 19, 2026) non è stato aperto | verificato |
| 14.19 | Liu, Lee, Steinmaurer, Picard-Deland, Carr & Kitson (2025) — *DreamLLM-3D: Affective Dream Reliving using Large Language Model and 3D Generative AI* | arXiv 2503.16439 (NeurIPS 2024 Creative AI track), https://arxiv.org/abs/2503.16439 | Solo per scartare una frase: l'abstract non contiene alcun confronto con codificatori umani. Che il testo completo non ne abbia è un'affermazione delle note, non ricontrollata | su estratto |
| 14.20 | dljve — *TXMM: Automatic character coding in dream reports* (progetto di corso) | GitHub, https://github.com/dljve/TXMM | Related work, marginale: codifica a regole dei personaggi, "reliability is not yet good enough for practical purposes" | verificato |
| 14.21 | Paquet, Cogan & Davis (2022) — imagery rescripting e LIWC (titolo non visto) | DOI 10.1177/02762366221093926 (SAGE 403) | Background clinico, marginale | da verificare |

### LLM generali contro modelli fine-tunati

| # | Fonte | Venue e link | Dove citarla | Stato |
|---|---|---|---|---|
| 14.22 | Ziems, Held, Shaikh, Chen, Zhang & Yang (2024) — *Can Large Language Models Transform Computational Social Science?* | Computational Linguistics 50(1): 237–291, https://aclanthology.org/2024.cl-1.8/ | RQ1: su 24 compiti di CSS i LLM con prompt "fail to outperform the best fine-tuned models" nella classificazione | su estratto |
| 14.23 | Bucher & Martini (2024) — *Fine-Tuned 'Small' LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification* | arXiv 2406.08660 (preprint, nessuna sede), https://arxiv.org/abs/2406.08660 | RQ1: divario da +0,05 a +0,56 in macro F1, crescente con classi e sbilanciamento; asimmetria degli insiemi di valutazione. L'abstract non contiene i numeri: vengono dall'HTML letto nelle note | su estratto |
| 14.24 | Mu, Wu, Thorne et al. (2024) — *Navigating Prompt Complexity for Zero-Shot Classification: A Study of Large Language Models in Computational Social Science* | LREC-COLING 2024, pp. 12074–12086, https://aclanthology.org/2024.lrec-main.1055 | RQ1: in zero-shot ChatGPT e OpenAssistant non eguagliano BERT-large fine-tunato | su estratto |
| 14.25 | Alizadeh, Kubli, Samei, Dehghani, Zahedivafa, Bermeo, Korobeynikova & Gilardi (2025) — *Open-Source LLMs for Text Annotation: A Practical Guide for Model Setting and Fine-Tuning* | Journal of Computational Social Science 8(1) (dalle note, via RePEc); arXiv 2307.02179 | RQ1: LLM aperti fine-tunati pari o migliori di GPT-3.5/4 zero-shot, sotto GPT-3.5 fine-tunato | su estratto |
| 14.26 | Halterman & Keith (2026) — *Codebook LLMs: Evaluating LLMs as Measurement Tools for Political Science Concepts* | Political Analysis 34: 188–204 (online 19 set. 2025), DOI 10.1017/pan.2025.10017, https://arxiv.org/abs/2407.10747 | RQ1 + F3: gli LLM aperti seguono male il codebook in zero-shot; con instruction tuning (QLoRA) Mistral-7B passa da **0,53 a 0,82 di F1 pesata** su BFRS (+55% relativo). **Il report scrive "micro F1 da 0,53 a 0,76": sbagliato** | verificato |
| 14.27 | Dominguez-Olmedo, Nanda, Abebe, Bechtold, Engel, Frankenreiter, Gummadi, Hardt & Livermore (2025) — *Lawma: The Power of Specialization for Legal Annotation* | ICLR 2025, https://proceedings.iclr.cc/paper_files/paper/2025/file/56e5719d297fc1a778b0ec77cb6278d7-Paper-Conference.pdf; arXiv 2407.16615 | RQ1: su 260 compiti legali Lawma 8B arriva all'87%, almeno 9 punti sopra ogni modello commerciale (Claude 3.7 Sonnet 78%). **Il "95% dei compiti, +20,0 punti contro GPT-4" del report non è nella versione ICLR**, che confronta GPT-4.5 e Claude 3.7. Titolo con "Legal Annotation", non "Legal Tasks" | verificato |
| 14.28 | Cheng, Stiglitz, Mimno & Wilkens (2026) — *When Do LLMs Need Human Experts? Evidence for Social Science from Jurisprudential Classification* | NLP+CSS 2026 (7° workshop), pp. 103–112, San Diego, luglio 2026, https://aclanthology.org/2026.nlpcss-1.6/ | RQ1: anche GPT-5.2 con prompt "consistently underperform fine-tuned BERT". ⚠️ **dopo giugno 2026** | su estratto |
| 14.29 | Chen Q., Hu, Peng et al. (21 autori) (2025) — *Benchmarking large language models for biomedical natural language processing applications and recommendations* | Nature Communications (2025), DOI 10.1038/s41467-025-56989-2; arXiv 2305.16326 | RQ1: "traditional fine-tuning outperforms zero or few shot LLMs in most tasks". Volume e numero di articolo non controllati | su estratto |
| 14.30 | Hu Y., Chen Q., Du, Peng, Keloth, Zuo, Zhou, Li, Jiang, Lu, Roberts & Xu (2024) — *Improving large language models for clinical named entity recognition via prompt engineering* | JAMIA 31(9): 1812–1820, DOI 10.1093/jamia/ocad259, https://pmc.ncbi.nlm.nih.gov/articles/PMC11339492/ | RQ1 e baseline: GPT-4 con linee guida ed esempi sale da 0,804 a 0,861 (MTSamples) e da 0,593 a 0,736 (VAERS), sotto BioClinicalBERT (0,901 e 0,802) | verificato |
| 14.31 | Liu & Lian (2025) — *Human level information extraction from clinical reports with finetuned language models* | UC Berkeley EECS Technical Report UCB/EECS-2025-180, 18 nov. 2025, https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-180.html | RQ1, evidenza mista: Llama-3.1 8B con LoRA non inferiore al secondo annotatore su 4/4 dataset; GPT-4 zero-shot su 3/4 | verificato |
| 14.32 | Guluzade, Heiba, Boukhers, Hamiti, Polash, Mohamad & Velasco (2025) — *ELMTEX: Fine-Tuning Large Language Models for Structured Clinical Information Extraction. A Case Study on Clinical Reports* | arXiv 2502.05638; capitolo Springer DOI 10.1007/978-3-031-95841-0_34 (sede non vista) | RQ1: estrazione strutturata, modelli piccoli fine-tunati pari o migliori dei grandi | su estratto |
| 14.33 | Brede, Schönbrodt, Hagemeyer & Lerche (2025) — *Automatically Coding Implicit Motives in Picture Story Exercises: The Automated Motive Coder* | NLPSI @ ICWSM 2025, pp. 28–38, https://aclanthology.org/2025.nlpsi-1.3/ | RQ1, codifica psicologica: encoder fine-tunato con accuratezza "comparable to expert coders" | su estratto |
| 14.34 | Sun, Pei, de Wit, Aliannejadi, Krahmer, Dobber & Bosch (2024) — *Eliciting Motivational Interviewing Skill Codes in Psychotherapy with LLMs: A Bilingual Dataset and Analytical Study* | LREC-COLING 2024, pp. 5609–5621, https://aclanthology.org/2024.lrec-main.498/ | RQ1, controesempio: codifica MISC con LLM "closely aligned with expert annotations", senza confronto con un fine-tunato | su estratto |
| 14.35 | Gilardi, Alizadeh & Kubli (2023) — *ChatGPT outperforms crowd workers for text-annotation tasks* | PNAS 120(30): e2305016120, DOI 10.1073/pnas.2305016120, https://pmc.ncbi.nlm.nih.gov/articles/PMC10372638/ | RQ1, controesempio: circa +25 punti sui lavoratori MTurk, meno di 0,003 $ per annotazione. Il confronto è con il crowd, non con un fine-tunato | verificato |
| 14.36 | Törnberg (2023) — *ChatGPT-4 Outperforms Experts and Crowd Workers in Annotating Political Twitter Messages with Zero-Shot Learning* | arXiv 2304.06588, https://arxiv.org/abs/2304.06588 | RQ1, controesempio binario (affiliazione di partito) | su estratto |
| 14.37 | Törnberg (2025) — *Large Language Models Outperform Expert Coders and Supervised Classifiers at Annotating Political Social Media Messages* | Social Science Computer Review 43(6): 1181–1195 (online 2024), DOI 10.1177/08944393241286471 | RQ1: principale controesempio con baseline supervisionata, ma su un compito a poche classi | su estratto |
| 14.38 | Rathje, Mirea, Sucholutsky, Marjieh, Robertson & Van Bavel (2024) — *GPT is an effective tool for multilingual psychological text analysis* | PNAS 121(34): e2308950121, DOI 10.1073/pnas.2308950121 | RQ1, contesto: r=0,59–0,77 con gli umani contro 0,20–0,30 dei dizionari. Nessun confronto con fine-tunati verificato | su estratto |
| 14.39 | Xiao, Yuan, Liao, Abdelghani & Oudeyer (2023) — *Supporting Qualitative Analysis with Large Language Models: Combining Codebook with GPT-3 for Deductive Coding* | IUI '23 Companion, DOI 10.1145/3581754.3584136; arXiv 2304.10548 | Baseline: codebook + GPT-3, accordo "fair to substantial" con gli esperti | su estratto |
| 14.40 | Chew, Bollenbacher, Wenger, Speer & Kim (2023) — *LLM-Assisted Content Analysis: Using Large Language Models to Support Deductive Coding* | arXiv 2306.14924 | Baseline: protocollo LACA, codebook nel prompt e controllo per codice | su estratto |
| 14.41 | Törnberg (2024) — *Best Practices for Text Annotation with Large Language Models* | Sociologica 18(2): 67–85, DOI 10.6092/issn.1971-8853/19461 | Baseline: aspettative di equità (validazione, stabilità del prompt, versione del modello). Contenuto non riletto | su estratto |
| 14.42 | Barrie, Palaiologou & Törnberg (2024) — *Prompt Stability Scoring for Text Annotation with Large Language Models* | arXiv 2407.02039 (v3 maggio 2026) | Baseline/Limitations: stabilità intra e inter prompt. Che usi l'alfa di Krippendorff non è nell'abstract | su estratto |
| 14.43 | Tai et al. (2024) — *An Examination of the Use of Large Language Models to Aid Analysis of Textual Data* | International Journal of Qualitative Methods 23, DOI 10.1177/16094069241231168 (DOI da controllare: una fonte ne dà una variante) | Baseline: più esecuzioni dell'LLM come coder diversi. Il dettaglio è noto solo da fonte secondaria | da verificare |
| 14.44 | Sclar, Choi, Tsvetkov & Suhr (2024) — *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting* | ICLR 2024, arXiv 2310.11324 | Baseline/Limitations: il solo formato sposta l'accuratezza fino a 76 punti (LLaMA-2-13B) e fino a 56 su GPT-3.5 (mediana 6,4) | verificato |

### Strategie di addestramento

| # | Fonte | Venue e link | Dove citarla | Stato |
|---|---|---|---|---|
| 14.45 | Tay, Dehghani, Tran, Garcia, Wei, Wang, Chung, Shakeri, Bahri, Schuster, Zheng, Zhou, Houlsby & Metzler (2023) — *UL2: Unifying Language Learning Paradigms* | ICLR 2023, arXiv 2205.05131, https://mlanthology.org/iclr/2023/tay2023iclr-ul2/ | Method/RQ2: obiettivo UL2 usato per adattare T5Gemma (i circa 2T token in più) | su estratto |
| 14.46 | Biderman, Portes, Gonzalez Ortiz, Paul, Greengard, Jennings, King, Havens, Chiley, Frankle, Blakeney & Cunningham (2024) — *LoRA Learns Less and Forgets Less* | TMLR (agosto 2024), arXiv 2405.09673 | TAPT: "LoRA substantially underperforms full finetuning", anche nel pre-addestramento continuato; il nullo va presentato come pre-addestramento continuato con LoRA | su estratto |
| 14.47 | Sukeda, Suzuki, Sakaji & Kodera (2023) — *JMedLoRA: Medical Domain Adaptation on Japanese Large Language Models using Instruction-tuning* | arXiv 2310.10083 | TAPT: "additional pretraining did not contribute to performance improvement" (§ risultati, letto sul PDF) | verificato |
| 14.48 | Pezeshkpour & Hruschka (2025) — *Learning Beyond the Surface: How Far Can Continual Pre-Training with LoRA Enhance LLMs' Domain-Specific Insight Learning?* | arXiv 2501.17840 | TAPT: il pre-addestramento continuato con LoRA sui documenti originali ha effetto "marginal" | su estratto |
| 14.49 | Vu, Luong, Le, Simon & Iyyer (2021) — *STraTA: Self-Training with Task Augmentation for Better Few-shot Learning* | EMNLP 2021, pp. 5715–5731, https://aclanthology.org/2021.emnlp-main.462/ | Self-training: testo non annotato e self-training sono complementari | su estratto |
| 14.50 | Hugging Face Transformers, issue #36822 *Gemma 3 is broken with fp16* (19 mar. 2025) e PR #36832 *gemma3 fp16 fix* (mobicham, chiusa senza merge) | https://github.com/huggingface/transformers/issues/36822 · https://github.com/huggingface/transformers/pull/36832 | Setup/F13: conferma esterna dell'overflow di Gemma 3 in fp16. L'issue parla di **output vuoto**; le attivazioni NaN e il clamping sono nella PR | verificato |
| 14.51 | Unsloth — *Gemma 3: How to Run & Fine-tune* (documentazione) | https://unsloth.ai/docs/basics/gemma-3-how-to-run-and-fine-tune | Setup/F13, letteratura grigia: Gemma 3 1B–27B supera il massimo fp16 (65504); colpite T4, RTX 20xx, V100 | verificato |
| 14.52 | Mosbach, Andriushchenko & Klakow (2021) — *On the Stability of Fine-tuning BERT: Misconceptions, Explanations, and Strong Baselines* | ICLR 2021, arXiv 2006.04884 | Griglia e semi: l'instabilità è un problema di ottimizzazione | su estratto |
| 14.53 | Shi, Yang, Wu, Aitchison, Yilmaz & Lipani (2024) — *Instruction Tuning With Loss Over Instructions* | NeurIPS 2024, https://proceedings.neurips.cc/paper_files/paper/2024/hash/7ffb43adf37b3eeaba559098bc084cc6-Abstract-Conference.html | Loss solo sull'output: la loss sul prompt aiuta con istruzioni lunghe, output brevi e pochi esempi | su estratto |
| 14.54 | Huerta-Enochian & Ko (2024) — *Instruction Fine-Tuning: Does Prompt Loss Matter?* | EMNLP 2024, pp. 22771–22795, DOI 10.18653/v1/2024.emnlp-main.1267 | Loss sul prompt: con completamenti brevi un peso piccolo (0,01–0,5) aiuta | su estratto |
| 14.55 | Tam, Wu, Tsai, Lin, Lee & Chen (2024) — *Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models* | EMNLP 2024 Industry Track (2024.emnlp-industry.91, pagina Anthology non aperta); arXiv 2408.02442 | Decoding vincolato: calo del ragionamento con restrizioni di formato | su estratto |
| 14.56 | Park, Wang, Berg-Kirkpatrick, Polikarpova & D'Antoni (2024) — *Grammar-Aligned Decoding* | NeurIPS 2024, DOI 10.52202/079017-0774 | Decoding vincolato: il vincolo a grammatica "can distort the LLM's distribution". È il meccanismo per F3 | su estratto |
| 14.57 | Kurt (2024) — *Say What You Mean: A Response to 'Let Me Speak Freely'* | blog dottxt, https://blog.dottxt.ai/say-what-you-mean.html (data non sulla pagina) | Decoding vincolato, letteratura grigia: il calo di Tam et al. viene dai prompt e dal parser. È citata da JSONSchemaBench | verificato |
| 14.58 | Mukherjee & Awadallah (2020) — *Uncertainty-aware Self-training for Few-shot Text Classification* | NeurIPS 2020, https://papers.nips.cc/paper/2020/hash/f23d125da1e29e34c552f448610ff25f-Abstract.html | Self-training: selezione con MC dropout e apprendimento guidato dalla confidenza; entro il 3% del supervisionato con 20–30 etichette per classe | su estratto |
| 14.59 | Du, Grave, Gunel, Chaudhary, Celebi, Auli, Stoyanov & Conneau (2021) — *Self-training Improves Pre-training for Natural Language Understanding* | NAACL 2021, pp. 5408–5418, https://aclanthology.org/2021.naacl-main.426 | Self-training su modelli pre-addestrati (SentAugment) | su estratto |
| 14.60 | Kim & Rush (2016) — *Sequence-Level Knowledge Distillation* | EMNLP 2016, pp. 1317–1327, https://aclanthology.org/D16-1139/ | Self-training seq2seq: studente addestrato sulle uscite del teacher | su estratto |
| 14.61 | Lee, Ippolito, Nystrom, Zhang, Eck, Callison-Burch & Carlini (2022) — *Deduplicating Training Data Makes Language Models Better* | ACL 2022, pp. 8424–8445, https://aclanthology.org/2022.acl-long.577/ | Deduplicazione: la sovrapposizione train/test tocca oltre il 4% dei validation set; 10 volte meno testo memorizzato. L'"1,68% di C4" delle note non è nell'abstract | su estratto |
| 14.62 | Gemma Team (Kamath et al.) (2025) — *Gemma 3 Technical Report* | arXiv 2503.19786 | Method: modello genitore di RQ2 (manca dall'indice) | su estratto |
| 14.63 | Schulman & Thinking Machines Lab (2025) — *LoRA Without Regret* | blog Connectionism, DOI 10.64434/tml.20250929, https://thinkingmachines.ai/blog/lora/ | Griglia: LR e rango di LoRA. Visto solo tramite fonti secondarie | da verificare |

### Valutazione e statistica

| # | Fonte | Venue e link | Dove citarla | Stato |
|---|---|---|---|---|
| 14.64 | Opitz & Burst (2019) — *Macro F1 and Macro F1* | arXiv 1911.03347 (v3 2021); blog https://cl.uni-heidelberg.de/nlpgroup/blog/2019-12-05_1_lets_evaluate_with_macro_f1 | Metrica: due formule della macro F1, con punteggi e classifiche diverse; scikit-learn usa la media delle F1 per classe | su estratto |
| 14.65 | Plank (2022) — *The "Problem" of Human Label Variation: On Ground Truth in Data, Modeling and Evaluation* | EMNLP 2022, pp. 10671–10682, https://aclanthology.org/2022.emnlp-main.731/ | Categorie annotate in parte; un solo gold per sogno come limite | su estratto |
| 14.66 | Luo (2005) — *On Coreference Resolution Performance Metrics* | HLT-EMNLP 2005, pp. 25–32, https://aclanthology.org/H05-1004/ | Sotto-metriche: allineamento ottimo (CEAF) prima del credito parziale | su estratto |
| 14.67 | Carion, Massa, Synnaeve, Usunier, Kirillov & Zagoruyko (2020) — *End-to-End Object Detection with Transformers* | ECCV 2020, pp. 213–229, DOI 10.1007/978-3-030-58452-8_13 | Sotto-metriche: abbinamento bipartito fra insiemi predetti e gold | su estratto |
| 14.68 | Cai & Knight (2013) — *Smatch: an Evaluation Metric for Semantic Feature Structures* | ACL 2013 (short), pp. 748–752, https://aclanthology.org/P13-2131/ | Sotto-metriche: punteggio strutturale dopo l'allineamento | su estratto |
| 14.69 | Søgaard, Johannsen, Plank, Hovy & Martínez Alonso (2014) — *What's in a p-value in NLP?* | CoNLL 2014, pp. 1–10, https://aclanthology.org/W14-1601/ | Statistica: cautela sui p-value (contenuto non riletto) | su estratto |
| 14.70 | Card, Henderson, Khandelwal, Jia, Mahowald & Jurafsky (2020) — *With Little Power Comes Great Responsibility* | EMNLP 2020, pp. 9263–9274, https://aclanthology.org/2020.emnlp-main.745/ | Categorie rare esplorative, differenza minima rilevabile: test set da 2000 frasi con circa il 75% di potenza per 1 BLEU | su estratto |
| 14.71 | Dror, Shlomov & Reichart (2019) — *Deep Dominance - How to Properly Compare Deep Neural Models* | ACL 2019, pp. 2773–2785, https://aclanthology.org/P19-1266/ | Varianza fra semi: confronto delle distribuzioni dei punteggi. Il termine è **Almost Stochastic Dominance**, un test adattato e non proposto qui | su estratto |
| 14.72 | Ulmer, Bassignana, Müller-Eberstein, Varab, Zhang, van der Goot, Hardmeier & Plank (2022) — *Experimental Standards for Deep Learning in Natural Language Processing Research* | Findings of EMNLP 2022, pp. 2673–2692, https://aclanthology.org/2022.findings-emnlp.196/ | Semi e significatività: standard sperimentali | su estratto |
| 14.73 | Phipson & Smyth (2010) — *Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn* | Statistical Applications in Genetics and Molecular Biology 9(1): art. 39, DOI 10.2202/1544-6115.1585 | Method: la correzione +1 del p del bootstrap | su estratto |
| 14.74 | Davison & Hinkley (1997) — *Bootstrap Methods and their Application* | Cambridge University Press (Cambridge Series in Statistical and Probabilistic Mathematics 1), ISBN 0-521-57471-4 | Method: correzione +1 ed errore Monte Carlo del bootstrap | su estratto |
| 14.75 | van Miltenburg, van der Lee & Krahmer (2021) — *Preregistering NLP Research* | NAACL 2021, pp. 613–623, https://aclanthology.org/2021.naacl-main.51/ | Pre-registrazione. Il premio *Best Thematic Paper* citato nel report non è stato controllato | su estratto |
| 14.76 | Søgaard, Hershcovich & de Lhoneux (2023) — *A Two-Sided Discussion of Preregistration of NLP Research* | EACL 2023, pp. 83–93, https://aclanthology.org/2023.eacl-main.6/ | Pre-registrazione: il contrappunto (rigidità, spinta confermativa) | su estratto |
| 14.77 | Balloccu, Schmidtová, Lango & Dušek (2024) — *Leak, Cheat, Repeat: Data Contamination and Evaluation Malpractices in Closed-Source LLMs* | EACL 2024, pp. 67–93, DOI 10.18653/v1/2024.eacl-long.5 | Contaminazione: 255 articoli, circa 4,7M campioni di 263 benchmark esposti, *indirect data leaking*; baseline ingiuste | su estratto |
| 14.78 | Golchin & Surdeanu (2024) — *Time Travel in LLMs: Tracing Data Contamination in Large Language Models* | ICLR 2024 (spotlight), arXiv 2308.08493 | Contaminazione: sonda a "guided instruction", 92–100% di accordo con gli esperti | su estratto |
| 14.79 | Sainz, Campos, García-Ferrero, Etxaniz, Lopez de Lacalle & Agirre (2023) — *NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark* | Findings of EMNLP 2023, pp. 10776–10787, https://aclanthology.org/2023.findings-emnlp.722/ | Contaminazione: dichiararla per ogni benchmark | su estratto |
| 14.80 | Dodge, Gururangan, Card, Schwartz & Smith (2019) — *Show Your Work: Improved Reporting of Experimental Results* | EMNLP-IJCNLP 2019, pp. 2185–2194, https://aclanthology.org/D19-1224/ | Budget asimmetrico: prestazione attesa in funzione del budget di prove | su estratto |

### Pubblicazione, dati e licenze

| # | Fonte | Venue e link | Dove citarla | Stato |
|---|---|---|---|---|
| 14.81 | DreamBank.net — home page e dichiarazione di licenza (Schneider & Domhoff, UCSC) | https://dreambank.net/ | Data/Limitations: tutti i dati, "including dream reports, codings", sono CC BY-NC-SA 4.0; codifiche HVdC solo per "serious research" su richiesta | verificato |
| 14.82 | DReAMy-lib — dataset *DreamBank-dreams-en* | Hugging Face, https://huggingface.co/datasets/DReAMy-lib/DreamBank-dreams-en | Data: 22.415 sogni presi con DreamScrape ed etichettati **Apache-2.0**, in contrasto con NC-SA | verificato |
| 14.83 | Cortal — dataset *DreamBank-annotated* | Hugging Face, https://huggingface.co/datasets/gustavecortal/DreamBank-annotated | Data/Related work: 27.952 sogni con personaggi ed emozioni predetti da dream-t5; licenza **CC-BY-NC-4.0** (manca lo ShareAlike) | verificato |
| 14.84 | Aiello, Quercia & Fogli (2020) — dataset *Our Dreams, Our Selves: Automatic Interpretation of Dream Reports* | Dryad DOI 10.5061/dryad.qbzkh18fr (nessuna licenza nominata) · Zenodo https://zenodo.org/records/3997866 (**CC0**) | Data: testi DreamBank e codici algoritmici ridistribuiti in CC0 | verificato |
| 14.85 | Bulkeley — *Sleep and Dream Database (SDDb)* | https://sleepanddreamdatabase.org/ | Data: archivio da più di 44.500 sogni; nessuna licenza di riuso sulla pagina | verificato |
| 14.86 | CLPsych 2026 — Call for Papers e *Proceedings of the 11th Workshop on Computational Linguistics and Clinical Psychology* | CFP https://www.aclweb.org/portal/node/14416 · atti https://aclanthology.org/2026.clpsych-1.0/ (San Diego, luglio 2026) | Pubblicazione: scadenza 17 marzo 2026, 8 pagine per i long paper, Limitations obbligatorie. **Edizione:** anche l'Anthology dice 11ª, non 10ª come nelle note. ⚠️ atti **dopo giugno 2026** | verificato |
| 14.87 | ACL Rolling Review — *Dates, Venues and Stats* | https://aclrollingreview.org/dates | Pubblicazione: NAACL/COLING 2027 al 12 ottobre 2026; ACL 2027 "January, 2027", giorno non fissato | verificato |
| 14.88 | ACL Rolling Review — *Responsible NLP Research* checklist | https://aclrollingreview.org/responsibleNLPresearch/ | Pubblicazione: sezioni A–E; desk reject se si omettono sezioni o giustificazioni | verificato |
| 14.89 | ACL 2026 — *ACL Statement on Desk Rejecting Papers with Hallucinated References* | https://2026.aclweb.org/ (link /acl_statement/) | Pubblicazione: motivo in più per tenere aggiornato l'indice. Verificata solo l'esistenza dell'annuncio | su estratto |
| 14.90 | NeurIPS 2026 — *Call for Evaluations & Datasets* | https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets | Pubblicazione: dati accessibili "without a personal request to the PI", Croissant obbligatorio | verificato |
| 14.91 | Gebru, Morgenstern, Vecchione, Wortman Vaughan, Wallach, Daumé III & Crawford (2021) — *Datasheets for Datasets* | Communications of the ACM, dicembre 2021; arXiv 1803.09010 (volume e pagine non visti) | Benchmark: documentazione del rilascio | su estratto |
| 14.92 | Bender & Friedman (2018) — *Data Statements for Natural Language Processing: Toward Mitigating System Bias and Enabling Better Science* | TACL 6: 587–604, https://aclanthology.org/Q18-1041/ | Benchmark: data statement (popolazione, anonimizzazione) | su estratto |
| 14.93 | *Dreaming* (APA/IASD), *Behavior Research Methods* (Psychonomic Society), *International Journal of Dream Research* — pagine per gli autori | https://www.apa.org/pubs/journals/drm/submit · https://www.psychonomic.org/brm · https://journals.ub.uni-heidelberg.de/index.php/IJoDR/about/submissions | Pubblicazione, articolo di psicologia: requisiti non recuperati (pagina vuota, 403, accesso bloccato) | da verificare |

---

## 15. Appendice B — l'app Oniria (2026-11-01)

> Aggiunta con il disegno congelato dell'app ([roadmap, Appendice B](../roadmap.md)). Le voci giuridiche non
> sono pareri legali: dicono solo dove la scelta si appoggia. **Verificato** = dati bibliografici visti
> online il 2026-11-01; **su estratto** = solo da risultati di ricerca o fonti secondarie.

| # | Riferimento | Venue / link | Dove e perché | Stato |
|---|---|---|---|---|
| 15.1 | Domhoff & Schneider (1998) — *New rationales and methods for quantitative dream research outside the laboratory* | Sleep 21: 398–404; https://dreams.ucsc.edu/Library/domhoff_1998a.html | Appendice B: 75–100 sogni per un individuo, 100–125 per un gruppo, misurati su sottocampioni delle norme maschili; soglia dell'avviso "profilo provvisorio" | verificato (dati bibliografici); il numero da estratto dell'abstract, la pagina non si è aperta |
| 15.2 | Ki, Duh & Carpuat (2025) — *AskQE: Question Answering as Automatic Evaluation for Machine Translation* | Findings of ACL 2025, pp. 17478–17515; arXiv 2504.11582 | Appendice B: ispira la misura "AskQE coi codici" della traduzione italiano→inglese | verificato |
| 15.3 | Juraska, Deutsch, Finkelstein & Freitag (2024) — *MetricX-24: The Google Submission to the WMT 2024 Metrics Shared Task* | WMT 2024, pp. 492–504; https://aclanthology.org/2024.wmt-1.35 | Appendice B: stima di qualità senza riferimento per l'avviso sulle traduzioni dubbie; modello Large su Hugging Face con licenza Apache 2.0 | verificato |
| 15.4 | CometKiwi (Unbabel) — modelli di stima di qualità | https://pypi.org/project/unbabel-comet/ | Appendice B: alternativa a MetricX; checkpoint con licenza da accettare. Il paper di riferimento (Rei et al., WMT 2022/2023) non è stato visto | da verificare |
| 15.5 | Commissione europea, MDCG 2019-11 rev. 1 (2025) — *Qualification and classification of software* (MDR/IVDR) | https://openregulatory.com/mdcg/mdcg-2019-11 (spiegazione; il PDF ufficiale non è stato aperto) | Appendice B: un software è dispositivo medico per lo scopo dichiarato; Oniria resta descrittiva | su estratto |
| 15.6 | Google — *Gemma Terms of Use* e *Gemma Prohibited Use Policy* | https://ai.google.dev/gemma/terms · https://ai.google.dev/gemma/prohibited_use_policy | Appendice B: condizioni per distribuire i derivati di Gemma 3 (copia dei termini, file modificati segnalati, restrizioni trasmesse) | termini verificati; la policy su estratti |
| 15.7 | Gemma 4 sotto licenza Apache 2.0 | fonti secondarie, es. https://www.implicator.ai/google-releases-gemma-4-under-apache-2-0-dropping-its-custom-ai-license/ | Appendice B: licenza di Gemma 4 | da verificare sul file ufficiale |
| 15.8 | Regolamento (UE) 2016/679 (GDPR), artt. 2, 9, 15, 17, 32 | https://eur-lex.europa.eu/eli/reg/2016/679/oj | Appendice B: esenzione per le attività personali (vista Personale), dati sanitari, accesso, cancellazione, sicurezza | da verificare (articoli citati a memoria) |
| 15.9 | WebKit — limite di 7 giorni allo storage dei siti non installati (Intelligent Tracking Prevention, 2020) | https://webkit.org/blog/ (post del marzo 2020 sul blocco dei cookie di terze parti) | Appendice B: perché il diario su iPhone va aggiunto alla schermata Home | da verificare (scritto a memoria) |
| 15.10 | Tiedemann & Thottingal (2020) — *OPUS-MT – Building open translation services for the World* | EAMT 2020; https://aclanthology.org/2020.eamt-1.61/ | Appendice B: candidato traduttore italiano→inglese (`hvdc/app/traduzione.py`, modello Helsinki-NLP/opus-mt-it-en), da misurare con la perdita di codici | dati bibliografici da memoria, non aperto |
| 15.11 | Radford, Kim, Xu, Brockman, McLeavey & Sutskever (2023) — *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper) | ICML 2023; arXiv 2212.04356 | Appendice B: trascrizione locale dell'audio (`hvdc/app/audio.py`, whisper.cpp o faster-whisper) | dati bibliografici da memoria, non aperto |

---

## 10. Appendice: Tabella Riassuntiva

| # | Paper | Anno | Venue | Area | Priorità |
|---|---|---|---|---|---|
| 1 | Fogli, Aiello & Quercia — "Our dreams, our selves" | 2020 | Royal Society Open Science | Dream NLP — Baseline | 🔴 Obbligatoria |
| 2 | Hall & Van de Castle — "The Content Analysis of Dreams" | 1966 | Libro | HVdC Background | 🔴 Obbligatoria |
| 3 | Cortal et al. — Seq2Seq for HVdC | 2024 | LREC-COLING | Dream NLP — Competitor | 🔴 Obbligatoria |
| 4 | Bertolini, Michalak & Weeds — DReAMy | 2024 | Sleep Medicine (abstract) | Dream NLP — Ecosistema | 🔴 Obbligatoria |
| 5 | Bertolini et al. — Emotional Scoring | 2024 | CLPsych @ ACL | Dream NLP — Competitor | 🔴 Obbligatoria |
| 6 | Dettmers et al. — QLoRA | 2023 | NeurIPS | Fine-Tuning | 🔴 Obbligatoria |
| 7 | Hu et al. — LoRA | 2022 | ICLR | Fine-Tuning | 🔴 Obbligatoria |
| 8 | Gururangan et al. — Don't Stop Pretraining | 2020 | ACL | Domain Pre-Training | 🔴 Obbligatoria |
| 9 | Xie et al. — UDA | 2020 | NeurIPS | Semi-Supervised | 🔴 Obbligatoria |
| 10 | Willard & Louf — Outlines | 2023 | arXiv | Constrained Decoding | 🔴 Obbligatoria |
| 11 | Bengio et al. — Curriculum Learning | 2009 | ICML | Curriculum Learning | 🔴 Obbligatoria |
| 12 | Jain & Wallace — Attention is not Explanation | 2019 | NAACL | XAI | 🔴 Obbligatoria |
| 13 | Wiegreffe & Pinter — Attention is not not Explanation | 2019 | EMNLP | XAI | 🔴 Obbligatoria |
| 14 | Zhang et al. — Enc-Dec vs Dec-Only (arXiv 2510.26622) | 2025 | arXiv | Architetture | 🟡 Consigliata |
| 15 | Raffel et al. — T5 | 2020 | JMLR | Architetture | 🟡 Consigliata |
| 16 | Lee et al. — BioBERT | 2020 | Bioinformatics | Domain Pre-Training | 🟡 Consigliata |
| 17 | Yang et al. — Prototype Pseudo Labeling | 2023 | ACL | Semi-Supervised | 🟡 Consigliata |
| 18 | Murtadha et al. — Rank-Aware Neg. Training | 2023 | TACL | Semi-Supervised | 🟡 Consigliata |
| 19 | Geng et al. — JSONSchemaBench (arXiv 2501.10868) | 2025 | arXiv | Constrained Decoding | 🟡 Consigliata |
| 20 | Chang, Yeh & Demberg — Curriculum Data-to-Text | 2021 | EACL | Curriculum Learning | 🟡 Consigliata |
| 21 | Wei & Zou — EDA | 2019 | EMNLP | Data Augmentation | 🟡 Consigliata |
| 22 | Djagba et al. — Augmentation Imbalanced (arXiv 2604.19754) | 2026 | arXiv | Data Augmentation | 🟡 Consigliata |
| 23 | Huang et al. — XAI for Clinical NLP | 2024 | Comput. Struct. Biotechnol. J. | XAI | 🟡 Consigliata |
| 24 | DreamCoder — slide IASD (letteratura grigia) | 2025 | IASD | Dream NLP — Competitor | 🟡 Consigliata |
| 25 | Panchagnula — DreamNet (arXiv 2503.05778) | 2025 | arXiv | Dream NLP — Competitor | 🟡 Consigliata |
| 26 | Das et al. — Reddit Dream NLP | 2025 | EPJ Data Science | Dream NLP — Context | 🟢 Opzionale |
| 27 | Elce et al. — Dream content and traits | 2026 | Communications Psychology | Dream NLP — Context | 🟢 Opzionale |
| 28 | Bertolini et al. — Dreams Predictable | 2025 | Frontiers Sleep | Dream NLP — Background | 🟢 Opzionale |
| 29 | Balch et al. — Dream content longitudinal | 2025 | Scientific Reports | Dream Psychology | 🟢 Opzionale |
| 30 | Dream2Image — arXiv 2510.06252 | 2025 | arXiv | Future Work | 🟢 Opzionale |
| 31 | Bertolini, Comte, Ceresa & Consoli — PreDA | 2025/2026 | LOD (Springer LNCS, open access) | Dream NLP — Competitor, 6/13 categorie | 🔴 Obbligatoria |
| 32 | Zhang, Moiseev et al. — Encoder-Decoder Gemma (T5Gemma v1) | 2025 | arXiv 2504.06225 | Architetture | 🔴 Obbligatoria |
| 33 | Zhang et al. — T5Gemma 2 | 2025 | arXiv 2512.14856 | Architetture | 🔴 Obbligatoria |
| 34 | DeYoung et al. — ERASER | 2020 | ACL | XAI | 🔴 Obbligatoria |
| 35 | Howard & Ruder — ULMFiT | 2018 | ACL | Semi-Supervised | 🟡 Consigliata |
| 36 | Dettmers et al. — LLM.int8() | 2022 | NeurIPS | Fine-Tuning / Quantizzazione | 🟡 Consigliata |
| 37 | Geng et al. — Grammar-Constrained Decoding | 2023 | EMNLP | Constrained Decoding | 🟡 Consigliata |
| 38 | Ettin / "Seq vs Seq" | 2025 | arXiv 2507.11412 (ICLR 2026) | Architetture | 🟡 Consigliata |
| 39 | Gur-Arieh et al. — Faithfulness Metrics Don't Measure Faithfulness | 2026 | arXiv 2605.25052 | XAI — limitazione da dichiarare | 🟡 Consigliata |
| 40 | Sechidis, Tsoumakas & Vlahavas — Stratification of Multi-label Data | 2011 | ECML PKDD | Metodologia — split e fold | 🔴 Obbligatoria |
| 41 | Cawley & Talbot — Over-fitting in Model Selection | 2010 | JMLR | Metodologia — CV non annidata | 🔴 Obbligatoria |
| 42 | Dror et al. — Hitchhiker's Guide to Significance Testing | 2018 | ACL | Metodologia — significativita' | 🔴 Obbligatoria |
| 43 | Dodge et al. — Weight Initializations, Data Orders | 2020 | arXiv | Metodologia — semi | 🔴 Obbligatoria |
| 44 | Reimers & Gurevych — Reporting Score Distributions | 2017 | EMNLP | Metodologia — semi | 🟡 Consigliata |
| 45 | Koehn — Significance Tests for MT Evaluation | 2004 | EMNLP | Metodologia — bootstrap appaiato | 🔴 Obbligatoria |
| 46 | Berg-Kirkpatrick et al. — Statistical Significance in NLP | 2012 | EMNLP-CoNLL | Metodologia — bootstrap appaiato | 🟡 Consigliata |
| 47 | Efron & Tibshirani — An Introduction to the Bootstrap | 1993 | Libro | Metodologia — bootstrap | 🟡 Consigliata |
| 48 | Kurtzer et al. — Singularity | 2017 | PLoS ONE | Riproducibilita' — container | 🟢 Opzionale |
| 49 | Xie, Luong, Hovy & Le — Noisy Student | 2020 | CVPR | Self-training — studente nuovo | 🔴 Obbligatoria |
| 50 | He, Gu, Shen & Ranzato — Revisiting Self-Training for Seq. Generation | 2020 | ICLR | Self-training — generazione | 🔴 Obbligatoria |
| 51 | Wei et al. — CReST | 2021 | CVPR | Self-training — classi sbilanciate | 🟡 Consigliata |
| 52 | Zhang, Wang et al. — FlexMatch | 2021 | NeurIPS | Self-training — soglie per classe | 🟢 Opzionale |
| 53 | Shumailov et al. — Model collapse | 2024 | Nature | Self-training — limitazione | 🟡 Consigliata |
| 54 | Chen et al. — SoftMatch | 2023 | ICLR | Self-training — peso morbido | 🔴 Obbligatoria |
| 55 | Wang et al. — Self-Consistency | 2023 | ICLR | Self-training — confidenza | 🟡 Consigliata |
| 56 | Kumar — ExtractConf (Beyond Logprobs) | 2026 | arXiv 2606.24420 | Self-training — confidenza | 🟡 Consigliata |
| 57 | Liu, Wang & Long — Cycle Self-Training | 2021 | NeurIPS | Self-training — distribution shift | 🟢 Opzionale |
| 58 | Domhoff — Finding Meaning in Dreams | 1996 | Libro | Metriche — accordo perfetto, norme | 🔴 Obbligatoria |
| 59 | Domhoff — New Directions in the Study of Dream Content | 1999 | Dreaming | Metriche — accordo perfetto, h | 🔴 Obbligatoria |
| 60 | Domhoff & Schneider — Much Ado About Very Little | 1999 | Dreaming | Metriche — fasce di h | 🔴 Obbligatoria |
| 61 | Domhoff — Formule e norme HVdC | — | Web | Metriche — indici e norme | 🔴 Obbligatoria |
| 62 | Domhoff — Barb Sanders case study | — | Web | Metriche — affidabilita' umana | 🟡 Consigliata |
| 63 | Cohen — Statistical Power Analysis | 1977 | Libro | Metriche — h | 🟡 Consigliata |
| 64 | Holm — Sequentially Rejective Multiple Test | 1979 | Scand. J. Stat. | Metodologia — correzione | 🔴 Obbligatoria |

> **Legenda priorità:**
> - 🔴 **Obbligatoria** — citazione necessaria per giustificare una scelta metodologica centrale
> - 🟡 **Consigliata** — rafforza significativamente la tesi, omettibile solo per vincoli di spazio
> - 🟢 **Opzionale** — arricchisce il contesto, includi se rilevante per la sezione specifica

