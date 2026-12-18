# Пошук наукових статей arXiv

Для одного й того самого корпусу порівнюю пошук за змістом і за словами. Окремо перевіряю, що змінюється, якщо шукати в коротких фрагментах замість повних анотацій.

**Результат.** На запит `BERT fine-tuning` BM25 одразу знайшов роботу про донавчання BERT. У першій п’ятірці векторного пошуку жоден заголовок не згадував BERT. Натомість для запиту про емоції в тексті обидва методи повернули однакові перші дві статті.

У [results](results/) зібрані результати запуску у Windows. Вивід PowerShell очищено від індикаторів прогресу й виправлено кодування. Для кроків 1–3 і 6 подано скорочені записи. Файли parquet і NumPy створюються локально на перших двох кроках. Наведені нижче висновки стосуються цієї вибірки.

## Як повторити експеримент

Потрібні Python 3.11 x64, [знімок arXiv із Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv) та окремий проєкт [Pinecone](https://app.pinecone.io/) із місцем для трьох індексів. Покладіть у корінь проєкту `arxiv.zip` або розпакований `arxiv-metadata-oai-snapshot.json`. Якщо присутні обидва, скрипт читає JSONL. У PowerShell з каталогу проєкту виконайте

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Впишіть ключ із розділу API Keys у `.env` після `PINECONE_API_KEY=`. Для кроків 01 і 02 ключ ще не потрібен. На кроці 02 модель завантажується з Hugging Face. Розмір батча за замовчуванням дорівнює 8, його можна змінити через `$env:EMBED_BATCH_SIZE`.

```powershell
.\.venv\Scripts\python.exe run.py 1
.\.venv\Scripts\python.exe run.py 2
.\.venv\Scripts\python.exe run.py 3
.\.venv\Scripts\python.exe run.py 4
.\.venv\Scripts\python.exe run.py 5
.\.venv\Scripts\python.exe run.py 6
```

Кожну команду запускаю після успішного завершення попередньої. Обгортка `run.py` викликає відповідний скрипт із `scripts/`, записує стандартний вивід у `results/` і вставляє його в README. Повторний запуск кроку очищає звіти цього й наступних кроків. Для іншого знімка даних потрібні чисті індекси, оскільки upsert не видаляє старих ID. Пакет `pinecone` замінює старий `pinecone-client` із прикладу курсу. Для ручного завантаження архіву клієнт Kaggle не потрібен.

## 1. Корпус і модель

### Відбір статей

Перші записи у знімку зосереджені в одному часовому періоді. Така вибірка непридатна для порівняння свіжих і старих публікацій. У [01_prepare_data.py](scripts/01_prepare_data.py) я проходжу весь файл і відбираю до 10 000 статей із первинною категорією `cs.LG`, `cs.CV`, `cs.CL`, `cs.AI`, `cs.NE` або `stat.ML`. Використовую резервуарну вибірку з фіксованим seed 42. Кожен придатний запис має однаковий шанс потрапити у вибірку, але пропорції категорій і років не вирівнюються. Для відтворення тих самих ID потрібен той самий знімок у тому самому порядку.

Рік беру з першої версії статті. За відсутності цієї дати використовую дату оновлення, яка може бути пізнішою. Відкидаю порожні заголовки й анотації, прибираю зайві пробіли та зберігаю до десяти авторів. Перед записом parquet перевіряю, чи є хоча б по п’ять кандидатів для обох пошуків із фільтрами.

З 3 294 281 запису у вибірку потрапили 10 000 статей за 1994–2026 роки. На дві категорії, cs.CV і cs.LG, припало 6 421 з них. До 2015 року опубліковано лише 300 робіт.

<!-- 1 -->
<details><summary>Результати кроку 01</summary>

````text
Прочитано 3 294 281 запис. Відібрано 10 000 статей.
Кандидати для фільтрів A=2158, B=300.
Категорії
cs.CV 3358
cs.LG 3063
cs.CL 1833
cs.AI 1104
stat.ML 451
cs.NE 191

Роки
1994 1
1997 2
1999 3
2000 6
2001 1
2002 2
2003 5
2004 9
2005 5
2006 9
2007 5
2008 7
2009 17
2010 22
2011 17
2012 56
2013 62
2014 71
2015 92
2016 156
2017 288
2018 387
2019 479
2020 665
2021 707
2022 787
2023 1040
2024 1291
2025 1642
2026 2166

Приклад: 2604.04937 | Sathish Sharath | cs.AI | 2026
Pramana: Fine-Tuning Large Language Models for Epistemic Reasoning through Navya-Nyaya
Збережено в data/arxiv_subset.parquet
````

</details>
<!-- /1 -->

### Вибір бази даних

Для цієї роботи я обрала Pinecone, бо керований сервіс дозволяє перевірити індексацію та фільтрацію без розгортання кластера. Це комерційний сервіс із власними умовами користування. На час відповіді впливає і мережа. Для приватного контуру я б розглянула [Qdrant](https://github.com/qdrant/qdrant) з відкритою ліцензією Apache 2.0. Його можна розгорнути самостійно або використовувати у хмарі, налаштувати HNSW, квантування і розміщення даних у пам’яті чи на диску. Для локального прототипу зручна [Chroma](https://github.com/chroma-core/chroma) з ліцензією Apache 2.0. У вбудованому режимі немає мережевої затримки, також доступні серверний і хмарний режими. Щоб порівняти швидкодію, я б виміряла p95 затримки й запити за секунду на одному корпусі за однакової повноти пошуку та конкурентності.

### Чому SPECTER2

У [картці моделі](https://huggingface.co/allenai/specter2_base) автори описують навчання на “over 6M triplets of scientific paper citations” і перелічують формати задач “Classification, Regression, Proximity (Retrieval), Adhoc Search”. Базова модель вчилася на зв’язках цитування, а для окремих форматів автори додатково навчали адаптери. Для пошуку близьких за темою статей це доречний сигнал. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) є компактною універсальною альтернативою з 384 компонентами. Перевагу SPECTER2 за релевантністю можна підтвердити тільки порівнянням на розмічених запитах.

Використовую базову модель без адаптерів за умовою роботи. У [спільному модулі](scripts/corpus.py) явно вибираю вихід першого токена CLS для документів, запитів і фрагментів. Для коротких запитів автори окремо пропонують адаптер ad hoc query. Тому запитання побутовою мовою є особливо цікавою перевіркою саме базової моделі.

### Метрика та ембеддинги

Картка описує отримання вектора, але не встановлює єдину обов’язкову метрику індексу. У [02_embed.py](scripts/02_embed.py) з’єдную заголовок і повну анотацію через ` [SEP] `. Модель читає до 512 токенів. Нормалізую результат і перевіряю розмірність 768 та норму кожного рядка перед записом у NumPy.

Для ненульових векторів $\cos(x,y)=\frac{x\cdot y}{\|x\|\|y\|}$. Після нормалізації знаменник дорівнює одиниці. Отже, косинусна схожість і скалярний добуток мають однакове значення. Для індексу вибрала cosine, щоб порівнювати напрямки векторів. Без нормалізації зміна метрики може змінити порядок сусідів.

<!-- 2 -->
<details><summary>Результати кроку 02</summary>

````text
1250/1250 пакетів за 1:18:09
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Збережено в embeddings/embeddings.npy
````

</details>
<!-- /2 -->

## 2. Індекс статей

[03_load_to_pinecone.py](scripts/03_load_to_pinecone.py) створює `arxiv-papers` у AWS us-east-1 і записує вектори пакетами по 200. ID `paper_i` відповідає позиції рядка в parquet. Зберігаю також оригінальний arXiv ID, заголовок, рік, категорію, до 200 символів авторів та 500 символів анотації. Скорочення зменшує обсяг метаданих і відповіді API. Це обмеження проєкту, тоді як Pinecone обмежує сумарний обсяг метаданих запису. Повна анотація доступна в parquet.

<!-- 3 -->
<details><summary>Результати кроку 03</summary>

````text
Індекс arxiv-papers створено.
50/50 пакетів за 03:41
Векторів в індексі arxiv-papers: 10000
````

</details>
<!-- /3 -->

## 3. Пошук і порівняння метрик

У [04_search.py](scripts/04_search.py) перший запит описує розпізнавання об’єктів на зображеннях. Для перевірки релевантності важливо, чи стаття справді стосується розпізнавання, адже робота про генерацію зображень теж може опинитися поруч у векторному просторі.

Для запиту про reinforcement learning група A охоплює поточний і чотири попередні календарні роки та основну категорію cs.LG. У групі B залишаються всі категорії вибірки до 2015 року. Відсутність спільних статей зумовлена самими фільтрами. За цим порівнянням не можна ізолювати вплив року, бо одночасно змінюється і категорія.

У локальній перевірці cosine, dot product і L2 дали ті самі п’ять статей у тому самому порядку. Максимальна похибка у формулі для квадрата відстані становила `1.01e-06`. Порядок у Pinecone теж збігся, хоча для першої статті я отримала 0,9141 проти 0,9140 локально. Без нормалізації скалярний добуток залежить ще й від довжин векторів, а L2 враховує різницю їхніх масштабів. Порівняння з Pinecone окреме, адже наближений пошук може пропустити сусіда, якого знаходить повний перебір.

Для запиту про розпізнавання об’єктів я б відкрила четверту статтю (*Transfer Learning for Illustration Classification*) раніше за першу. Вона безпосередньо стосується класифікації зображень. Першою вийшла оглядова робота про нейросимвольні системи. Різниця між ними лише 0,0042 за cosine у Pinecone. Сам бал не показує ймовірність правильної відповіді.

Для групи A серед 2 158 кандидатів у п’ятірку потрапили роботи cs.LG за 2022–2024 роки. Усі п’ять містили reinforcement learning у назві. У групі B з 300 кандидатів повернулися статті за 2010–2014 роки з cs.LG і cs.AI. Тут є й суміжні теми, зокрема багаторукі бандити.

<!-- 4 -->
<details><summary>Результати кроку 04</summary>

````text
======================================================================
1. Семантичний пошук: "teaching machines to recognize objects in pictures"
======================================================================
1. [score=0.9141] A Survey on Neural-symbolic Learning Systems
   cs.LG, 2021
   In recent years, neural systems have demonstrated highly effective learning ability and superior perception intelligence. However, they have been found to lack effective reasoning and cognitive abilit...
2. [score=0.9113] Semiotics Networks Representing Perceptual Inference
   cs.AI, 2023
   Every day, humans perceive objects and communicate these perceptions through various channels. In this paper, we present a computational model designed to track and simulate the perception of objects,...
3. [score=0.9106] Deep Learning Image Recognition for Non-images
   cs.LG, 2021
   Powerful deep learning algorithms open an opportunity for solving non-image Machine Learning (ML) problems by transforming these problems to into the image recognition problems. The CPC-R algorithm pr...
4. [score=0.9099] Transfer Learning for Illustration Classification
   cs.CV, 2018
   The field of image classification has shown an outstanding success thanks to the development of deep learning techniques. Despite the great performance obtained, most of the work has focused on natura...
5. [score=0.9094] Video Object Segmentation using Teacher-Student Adaptation in a Human Robot Interaction (HRI) Setting
   cs.CV, 2018
   Video object segmentation is an essential task in robot manipulation to facilitate grasping and learning affordances. Incremental learning is important for robotics in unstructured environments, since...

======================================================================
2A. "reinforcement learning": year >= 2022, category = cs.LG
======================================================================
1. [score=0.9698] Reinforcement Learning Algorithms: An Overview and Classification
   cs.LG, 2022
   The desire to make applications and machines more intelligent and the aspiration to enable their operation without human interaction have been driving innovations
 in neural networks, deep learning, an...
2. [score=0.9642] NARS vs. Reinforcement learning: ONA vs. Q-Learning
   cs.LG, 2022
   One of the realistic scenarios is taking a sequence of optimal actions to do a task. Reinforcement learning is the most well-known approach to deal with this kind
 of task in the machine learning commu...
3. [score=0.9621] Effective Reward Specification in Deep Reinforcement Learning
   cs.LG, 2024
   In the last decade, Deep Reinforcement Learning has evolved into a powerful tool for complex sequential decision-making problems. It combines deep learning's proficiency in processing rich input signa...
4. [score=0.9527] A Robust Policy Bootstrapping Algorithm for Multi-objective Reinforcement Learning in Non-stationary Environments
   cs.LG, 2023
   Multi-objective Markov decision processes are a special kind of multi-objective optimization problem that involves sequential decision making while satisfying the
 Markov property of stochastic process...
5. [score=0.9527] Reactive Exploration to Cope with Non-Stationarity in Lifelong Reinforcement Learning
   cs.LG, 2022
   In lifelong learning, an agent learns throughout its entire life without resets, in a constantly changing environment, as we humans do. Consequently, lifelong learning comes with a plethora of researc...

======================================================================
2B. "reinforcement learning": year < 2015, будь-яка категорія
======================================================================
1. [score=0.9597] Reinforcement Learning via AIXI Approximation
   cs.LG, 2010
   This paper introduces a principled approach for the design of a scalable general reinforcement learning agent. This approach is based on a direct approximation of
 AIXI, a Bayesian optimality notion fo...
2. [score=0.9424] Accelerating Reinforcement Learning by Composing Solutions of Automatically Identified Subtasks
   cs.AI, 2011
   This paper discusses a system that accelerates reinforcement learning by using transfer from related tasks. Without such transfer, even if two tasks are very similar at some abstract level, an extensi...
3. [score=0.9089] A Survey of Algorithms and Analysis for Adaptive Online Learning
   cs.LG, 2014
   We present tools for the analysis of Follow-The-Regularized-Leader (FTRL), Dual Averaging, and Mirror Descent algorithms when the regularizer (equivalently, prox-function or learning rate schedule) is...
4. [score=0.9080] Value-Directed Sampling Methods for POMDPs
   cs.AI, 2013
   We consider the problem of approximate belief-state monitoring using particle filtering for the purposes of implementing a policy for a partially-observable Markov decision process (POMDP). While part...
5. [score=0.9069] Towards Distribution-Free Multi-Armed Bandits with Combinatorial Strategies
   cs.LG, 2013
   In this paper we study a generalized version of classical multi-armed bandits (MABs) problem by allowing for arbitrary constraints on constituent bandits at each decision point. The motivation of this...

Порівняння видачі A і B:
   A: роки 2022–2024, категорії ['cs.LG']
   B: роки 2010–2014, категорії ['cs.AI', 'cs.LG']
   Спільних статей у топ-5: 0

======================================================================
3. Порівняння метрик на локальних ембеддингах: "teaching machines to recognize objects in pictures"
======================================================================

--- Cosine similarity ---
1. [0.9140] A Survey on Neural-symbolic Learning Systems
   cs.LG, 2021
   In recent years, neural systems have demonstrated highly effective learning ability and superior perception intelligence. However, they have been found to lack effective reasoning and cognitive abilit...
2. [0.9113] Semiotics Networks Representing Perceptual Inference
   cs.AI, 2023
   Every day, humans perceive objects and communicate these perceptions through various channels. In this paper, we present a computational model designed to track and simulate the perception of objects,...
3. [0.9106] Deep Learning Image Recognition for Non-images
   cs.LG, 2021
   Powerful deep learning algorithms open an opportunity for solving non-image Machine Learning (ML) problems by transforming these problems to into the image recognition problems. The CPC-R algorithm pr...
4. [0.9100] Transfer Learning for Illustration Classification
   cs.CV, 2018
   The field of image classification has shown an outstanding success thanks to the development of deep learning techniques. Despite the great performance obtained, most of the work has focused on natura...
5. [0.9094] Video Object Segmentation using Teacher-Student Adaptation in a Human Robot Interaction (HRI) Setting
   cs.CV, 2018
   Video object segmentation is an essential task in robot manipulation to facilitate grasping and learning affordances. Incremental learning is important for robotics in unstructured environments, since...

--- Dot product ---
1. [0.9140] A Survey on Neural-symbolic Learning Systems
   cs.LG, 2021
   In recent years, neural systems have demonstrated highly effective learning ability and superior perception intelligence. However, they have been found to lack effective reasoning and cognitive abilit...
2. [0.9113] Semiotics Networks Representing Perceptual Inference
   cs.AI, 2023
   Every day, humans perceive objects and communicate these perceptions through various channels. In this paper, we present a computational model designed to track and simulate the perception of objects,...
3. [0.9106] Deep Learning Image Recognition for Non-images
   cs.LG, 2021
   Powerful deep learning algorithms open an opportunity for solving non-image Machine Learning (ML) problems by transforming these problems to into the image recognition problems. The CPC-R algorithm pr...
4. [0.9100] Transfer Learning for Illustration Classification
   cs.CV, 2018
   The field of image classification has shown an outstanding success thanks to the development of deep learning techniques. Despite the great performance obtained, most of the work has focused on natura...
5. [0.9094] Video Object Segmentation using Teacher-Student Adaptation in a Human Robot Interaction (HRI) Setting
   cs.CV, 2018
   Video object segmentation is an essential task in robot manipulation to facilitate grasping and learning affordances. Incremental learning is important for robotics in unstructured environments, since...

--- L2-distance ---
1. [0.4146] A Survey on Neural-symbolic Learning Systems
   cs.LG, 2021
   In recent years, neural systems have demonstrated highly effective learning ability and superior perception intelligence. However, they have been found to lack effective reasoning and cognitive abilit...
2. [0.4211] Semiotics Networks Representing Perceptual Inference
   cs.AI, 2023
   Every day, humans perceive objects and communicate these perceptions through various channels. In this paper, we present a computational model designed to track and simulate the perception of objects,...
3. [0.4228] Deep Learning Image Recognition for Non-images
   cs.LG, 2021
   Powerful deep learning algorithms open an opportunity for solving non-image Machine Learning (ML) problems by transforming these problems to into the image recognition problems. The CPC-R algorithm pr...
4. [0.4243] Transfer Learning for Illustration Classification
   cs.CV, 2018
   The field of image classification has shown an outstanding success thanks to the development of deep learning techniques. Despite the great performance obtained, most of the work has focused on natura...
5. [0.4257] Video Object Segmentation using Teacher-Student Adaptation in a Human Robot Interaction (HRI) Setting
   cs.CV, 2018
   Video object segmentation is an essential task in robot manipulation to facilitate grasping and learning affordances. Incremental learning is important for robotics in unstructured environments, since...

Підсумок:
   топ-5 cosine == dot product: True
   топ-5 cosine == L2:          True
   топ-5 cosine (локально) == Pinecone: True
   max |L2^2 - (2 - 2*cos)|: 1.01e-06
````

</details>
<!-- /4 -->

## 4. Пошук у фрагментах

[05_chunking.py](scripts/05_chunking.py) бере 30 найдовших анотацій за кількістю слів. Для `arxiv-chunks-fixed` вікно має 50 слів, крок 40. Для `arxiv-chunks-semantic` об’єдную цілі речення до 50 слів. Довше речення залишаю одним фрагментом. Межі визначаю регулярним виразом, який може помилятися на скороченнях і формулах.

Фрагмент із цілих речень зазвичай легше інтерпретувати. Наприклад, якщо обмеження методу відірване від назви методу, вектор частини речення може втратити важливий зв’язок. Відсутність кінцевої пунктуації є приблизною ознакою розриву. Для оцінки змісту потрібно прочитати знайдені фрагменти. Порівняння абсолютних score саме по собі цього не показує.

Для непорожнього тексту з N слів кількість вікон дорівнює `1 + max(0, ceil((N − size)/(size − overlap)))`. Усі слова покриті й за нульового перекриття. Зі збільшенням overlap зростає шанс зберегти цілу фразу на межі. Водночас зростають витрати на кодування й ризик отримати кілька майже однакових фрагментів у топ-5.

| Розбиття | Фрагментів | Середня довжина у словах | Діапазон | Без кінцевої пунктуації |
|---|---:|---:|---:|---:|
| Вікно з перекриттям 10 слів | 240 | 46,4 | 13–50 | 204 |
| За реченнями | 238 | 38,0 | 13–104 | 0 |

У першій анотації вікно обривається на *A probability licenses*. У другому варіанті відразу видно продовження про те, що можна стверджувати для групи рішень і для окремого рішення. За збереження речень доводиться платити нерівномірною довжиною фрагментів. Межа 50 слів тут умовна.

При перекритті 10 слів обсяг тексту зріс з 9 042 до 11 142 слів (+23%), при 25 — до 16 867 (+87%). Для цих анотацій я б залишила розбиття за реченнями. Воно дає майже стільки ж векторів, як вікно з перекриттям 10, а уривки легше читати.

За запитом про обмежену кількість розмічених даних у перших уривках обох методів я не знайшла прямої відповіді. Загальний запит про покращення результатів дав зовсім різні теми — двомовну модель і обробку зображень рукописів. Для мовних моделей обидві стратегії поставили *How Much Weight Can Your LLM Bench?* та *Think Twice* на перші два місця, але з другої статті витягли різні уривки. На 30 анотаціях переваги за релевантністю я не встановила. Тут одночасно змінюються межі фрагментів і перекриття.

<!-- 5 -->
<details><summary>Результати кроку 05</summary>

````text
Вибрано статей: 30, слів в анотації: від 293 до 324

Статистика чанків:
Fixed-size (50 слів, overlap 10): чанків 240, слів у чанку: середнє 46.4, мін 13, макс 50
   без кінцевої пунктуації: 204 (85%), після першого з малої літери: 193 (80%)
Semantic (до 50 слів): чанків 238, слів у чанку: середнє 38.0, мін 13, макс 104
   без кінцевої пунктуації: 0 (0%), після першого з малої літери: 0 (0%)

Приклад для першої статті:
--- fixed ---
[0] Typed decision models return a probability distribution over options supplied by the caller, and software tends to act on that number as if it were a guarantee. 
We measure what it licenses, comparing the open-weight Laya, in five checkpoints, with Jev 1.13, available only through an API. A probability licenses
[1] Jev 1.13, available only through an API. A probability licenses a statement about groups of decisions, not about one decision, and a gate that promises an accuracy among the cases it decides alone keeps that promise only with a lower bound checked on data like its traffic. Across 190 exchangeable
[2] bound checked on data like its traffic. Across 190 exchangeable evaluations, a threshold chosen by point estimate breaks the promise in 147, Learn then Test keeps it in all of them, and a Beta lower-bound rule decides more items on average than Learn then Test in 128 and fewer in
--- semantic ---
[0] Typed decision models return a probability distribution over options supplied by the caller, and software tends to act on that number as if it were a guarantee. 
We measure what it licenses, comparing the open-weight Laya, in five checkpoints, with Jev 1.13, available only through an API.
[1] A probability licenses a statement about groups of decisions, not about one decision, and a gate that promises an accuracy among the cases it decides alone keeps
 that promise only with a lower bound checked on data like its traffic.
[2] Across 190 exchangeable evaluations, a threshold chosen by point estimate breaks the promise in 147, Learn then Test keeps it in all of them, and a Beta lower-bound rule decides more items on average than Learn then Test in 128 and fewer in none, without its guarantee.

Вплив overlap на кількість чанків (fixed-size, 50 слів):
   overlap= 0: чанків  193, збережено слів 9042 (1.00x від оригіналу)
   overlap= 5: чанків  212, збережено слів 9952 (1.10x від оригіналу)
   overlap=10: чанків  240, збережено слів 11142 (1.23x від оригіналу)
   overlap=20: чанків  302, збережено слів 14482 (1.60x від оригіналу)
   overlap=25: чанків  343, збережено слів 16867 (1.87x від оригіналу)

arxiv-chunks-fixed: 240 чанків завантажено
arxiv-chunks-semantic: 238 чанків завантажено

======================================================================
Запит: "training neural networks with limited labeled data"
======================================================================
--- Fixed-size ---
1. [score=0.9300] On Learning Causal Structures from Non-Experimental Data without Any Faithfulness Assumption (чанк 1)
   is no learning algorithm that converges to the truth for all possible CBNs (on the given set of variables). So the convergence property has to be sacrificed for...
2. [score=0.9266] On the Transfer of Collinearity to Computer Vision (чанк 2)
   a prototype model to exemplify the principle, then tested it systematically, and benchmarked it in the context of four use cases. Our cases are selected to spaw...
3. [score=0.9200] Decompose, Don't Expand: Capability-Independent AI Systems by Construction (чанк 4)
   nine, while the one task that does not decompose, labelling, remains sloped across the same range. Because the task leaves the model, a stock checkpoint suffice...
4. [score=0.9195] What's color got to do with it? Face recognition in grayscale (чанк 3)
   grayscale element in the training set impacts the accuracy achieved, and conclude that it does not. We demonstrate that using only grayscale images for both tra...
5. [score=0.9186] Innovation-Residual Auditing of Autonomous Analysis Agents: Localization, Detection Limits, Error Control, and Identifiability (чанк 7)
   under two percent, so the dimension of the representation rather than the volume of training data is the binding constraint....
--- Semantic ---
1. [score=0.9259] Loop-Count Schedules in Looped Transformers: An Empirical Study (чанк 3)
   If the sampled range includes R=1, so that some training steps run the block only once and compute the loss on that single pass, the gates collapse to 0.1-0.5 a...
2. [score=0.9245] On Learning Causal Structures from Non-Experimental Data without Any Faithfulness Assumption (чанк 1)
   This learning problem is known to be so hard that there is no learning algorithm that converges to the truth for all possible CBNs (on the given set of variable...
3. [score=0.9230] A List a Model May Read Is Not a Lookup: In-Context Tool Registries Fix Over-Refusal but Not Fabrication (чанк 2)
   The information is present, legible and declared complete, and the model does not use it for the one operation that requires it. A list a model may read is not ...
4. [score=0.9203] Confidence Is Not a Promise: A Reference Audit of Typed Decision Models (чанк 4)
   In four further domains, a fine-tuned Laya needs from 250 to 8,000 labels to be non-inferior to Jev, and does not get there on LIAR2....
5. [score=0.9188] Decompose, Don't Expand: Capability-Independent AI Systems by Construction (чанк 4)
   Because the task leaves the model, a stock checkpoint suffices: no task-specific training and no fine-tuning....

======================================================================
Запит: "experimental results show improvement over state-of-the-art methods"
======================================================================
--- Fixed-size ---
1. [score=0.9311] Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model (чанк 1)
   our knowledge, it is the first general-purpose model below one billion parameters, with a modern architecture and an Instruct variant, trained from scratch with...
2. [score=0.9281] On the Transfer of Collinearity to Computer Vision (чанк 2)
   a prototype model to exemplify the principle, then tested it systematically, and benchmarked it in the context of four use cases. Our cases are selected to spaw...
3. [score=0.9260] High Performance Software in Multidimensional Reduction Methods for Image Processing with Application to Ancient Manuscripts (чанк 7)
   programming language and using the GNU (GNUs Not Unix) Scientific Library (GSL) and the OpenCV (OPEN source Computer Vision) computer vision programming library...
4. [score=0.9239] What's color got to do with it? Face recognition in grayscale (чанк 3)
   grayscale element in the training set impacts the accuracy achieved, and conclude that it does not. We demonstrate that using only grayscale images for both tra...
5. [score=0.9234] Loop-Count Schedules in Looped Transformers: An Empirical Study (чанк 4)
   keeps the strength of a full layer, while the model can still be run at any R from 2 up to twice the largest trained value with validation loss within a few hun...
--- Semantic ---
1. [score=0.9415] High Performance Software in Multidimensional Reduction Methods for Image Processing with Application to Ancient Manuscripts (чанк 5)
   However it is very likely that other approaches will be more suitable in specific circumstance so we would still recommend that a range of these techniques are ...
2. [score=0.9359] Think Twice: The Metis-1.6 Technical Report (чанк 0)
   Metis is a bet that better data, better training methods and new architectures can buy what a bigger parameter count cannot, at a fraction of the cost....
3. [score=0.9337] What's color got to do with it? Face recognition in grayscale (чанк 3)
   We demonstrate that using only grayscale images for both training and testing achieves accuracy comparable to that achieved using only color images for deeper m...
4. [score=0.9319] High Performance Software in Multidimensional Reduction Methods for Image Processing with Application to Ancient Manuscripts (чанк 8)
   For the purposes of comparing the computational times and the image results, a CVA method is also implemented in C programming language and using the GNU (GNUs ...
5. [score=0.9313] Loop-Count Schedules in Looped Transformers: An Empirical Study (чанк 3)
   If the sampled range includes R=1, so that some training steps run the block only once and compute the loss on that single pass, the gates collapse to 0.1-0.5 a...

======================================================================
Запит: "understanding natural language with large pretrained models"
======================================================================
--- Fixed-size ---
1. [score=0.9474] How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models (чанк 0)
   Large language models (LLMs) are improving rapidly and now solve increasingly complex tasks. However, much of this progress is concentrated in domains that mode...
2. [score=0.9330] Think Twice: The Metis-1.6 Technical Report (чанк 0)
   Metis is a bet that better data, better training methods and new architectures can buy what a bigger parameter count cannot, at a fraction of the cost. Metis-1....
3. [score=0.9302] Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model (чанк 0)
   We present Alfa 1, a ~520M-parameter language model trained from scratch (own tokenizer, corpus and recipe, no pre-existing weights) with Spanish as the main la...
4. [score=0.9239] Think Twice: The Metis-1.6 Technical Report (чанк 7)
   close with the 10B-token ablations behind MoRE (Mixture of Recursive Experts), the looped architecture of Metis-1.7....
5. [score=0.9221] GRAFT: Restoring the Missing Sampling Interface in Continuous Diffusion Language Models (чанк 7)
   from 0.42-0.77x the human rate to 0.82-1.10x, a relative gain of 34-109%, and moves the entire word-frequency profile closer to human on every model tested, by ...
--- Semantic ---
1. [score=0.9454] How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models (чанк 0)
   Large language models (LLMs) are improving rapidly and now solve increasingly complex tasks. However, much of this progress is concentrated in domains that mode...
2. [score=0.9336] Think Twice: The Metis-1.6 Technical Report (чанк 1)
   Metis-1.6 is its latest step: two language models built from scratch by a single researcher, Praxis (2.94B parameters, 0.46B active per pass) and Logos (10.23B ...
3. [score=0.9327] Unsatz: Evaluating Scientific Discovery Without a Given Ansatz (чанк 4)
   Across 80 systems in 20 domains, nine language models solve between 21% and 60%. On the 64 deterministic systems, the two strongest agents solve 39 and 31, and ...
4. [score=0.9308] Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model (чанк 0)
   We present Alfa 1, a ~520M-parameter language model trained from scratch (own tokenizer, corpus and recipe, no pre-existing weights) with Spanish as the main la...
5. [score=0.9223] Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model (чанк 1)
   To the best of our knowledge, it is the first general-purpose model below one billion parameters, with a modern architecture and an Instruct variant, trained fr...
````

</details>
<!-- /5 -->

## 5. Гібридний пошук

У [06_hybrid_search.py](scripts/06_hybrid_search.py) BM25 індексує заголовки й анотації. Поле авторів використовую для перевірки видачі. Якщо ім’я зустрічається лише в метаданих, жоден із двох методів не бачить його напряму. Для точного пошуку за автором я б додала окреме поле з нормалізованими іменами.

RRF додає внески `1/(k + позиція)` з двох списків по десять кандидатів. Нумерація починається з одиниці, відсутній документ отримує нуль за цей список. При k=60 дві шості позиції дають 0,0303, а одна перша — 0,0164. Тому в гібридний топ-5 може потрапити стаття поза обома початковими п’ятірками. При k=1 для тих самих позицій отримаємо 0,2857 і 0,5. Перевагу дістає лідер одного списку.

У таблиці подано першу статтю кожного методу. У розгорнутому блоці нижче наведено п’ятірки та номери рядків для двох значень k.

<!-- leaders -->
| Запит | BM25 | SPECTER2 | RRF (k=60) |
|---|---|---|---|
| BERT fine-tuning | IsoBN: Fine-Tuning BERT with Isotropic Batch Normalization | Scalable Option Learning in High-Throughput Environments | Scalable Option Learning in High-Throughput Environments |
| Yann LeCun convolutional networks | Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence | Grouping Capsules Based Different Types | Grouping Capsules Based Different Types |
| making computers understand human emotions from text | A computational model implementing subjectivity with the 'Room Theory'. The case of detecting Emotion from Text | A computational model implementing subjectivity with the 'Room Theory'. The case of detecting Emotion from Text | A computational model implementing subjectivity with the 'Room Theory'. The case of detecting Emotion from Text |
<!-- /leaders -->

<!-- 6 -->
<details><summary>Результати кроку 06</summary>

````text
BERT fine-tuning
BM25
15.4181 IsoBN: Fine-Tuning BERT with Isotropic Batch Normalization
15.3433 On the Evolution of Syntactic Information Encoded by BERT's Contextualized Representations
14.2031 gaBERT -- an Irish Language Model
13.3038 FastBERT: a Self-distilling BERT with Adaptive Inference Time
12.8067 Monarch: Expressive Structured Matrices for Efficient and Accurate Training
Pinecone (cosine)
0.9382 Scalable Option Learning in High-Throughput Environments
0.9359 Ecole: A Gym-like Library for Machine Learning in Combinatorial Optimization Solvers
0.9355 SOCIA-EVO: Automated Simulator Construction via Dual-Anchored Bi-Level Optimization
0.9352 Multi-Agent Craftax: Benchmarking Open-Ended Multi-Agent Reinforcement Learning at the Hyperscale
0.9332 Explainable Reinforcement Learning for Formula One Race Strategy
RRF (k=60)
0.0164 Scalable Option Learning in High-Throughput Environments
0.0164 IsoBN: Fine-Tuning BERT with Isotropic Batch Normalization
0.0161 On the Evolution of Syntactic Information Encoded by BERT's Contextualized Representations
0.0161 Ecole: A Gym-like Library for Machine Learning in Combinatorial Optimization Solvers
0.0159 SOCIA-EVO: Automated Simulator Construction via Dual-Anchored Bi-Level Optimization
Рядки при k=60 і k=1: 1322 4851 5953 7714 247

Yann LeCun convolutional networks
BM25
23.1114 Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence
18.1989 Unlocking the Wisdom of Large Language Models: An Introduction to The Path to Artificial General Intelligence
8.8933 Quaternion-Valued Convolutional Neural Network Applied for Acute Lymphoblastic Leukemia Diagnosis
8.6614 Affine Invariance in Continuous-Domain Convolutional Neural Networks
8.3592 Indirect Adversarial Attacks via Poisoning Neighbors for Graph Convolutional Networks
Pinecone (cosine)
0.9470 Grouping Capsules Based Different Types
0.9452 Residual CNDS
0.9413 Activator: GLU Activation Function as the Core Component of a Vision Transformer
0.9413 How far can we go without convolution: Improving fully-connected networks
0.9411 CNN Is All You Need
RRF (k=60)
0.0164 Grouping Capsules Based Different Types
0.0164 Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence
0.0161 Residual CNDS
0.0161 Unlocking the Wisdom of Large Language Models: An Introduction to The Path to Artificial General Intelligence
0.0159 Quaternion-Valued Convolutional Neural Network Applied for Acute Lymphoblastic Leukemia Diagnosis
Рядки при k=60 і k=1: 3675 7523 738 4273 2260

making computers understand human emotions from text
BM25
20.5150 A computational model implementing subjectivity with the 'Room Theory'. The case of detecting Emotion from Text
16.3008 Emotion Experience, Expression, and Perception: Emotion Analysis on Multimodal Social Media Posts
15.9787 Women in ISIS Propaganda: A Natural Language Processing Analysis of Topics and Emotions in a Comparison with Mainstream Religious Group
14.8384 A cross-corpus study on speech emotion recognition
14.6378 Generating Hierarchical Explanations on Text Classification via Feature Interaction Detection
Pinecone (cosine)
0.9433 A computational model implementing subjectivity with the 'Room Theory'. The case of detecting Emotion from Text
0.9403 Emotion Experience, Expression, and Perception: Emotion Analysis on Multimodal Social Media Posts
0.9376 XED: A Multilingual Dataset for Sentiment Analysis and Emotion Detection
0.9373 Multi-Modal Sentiment Analysis with Dynamic Attention Fusion
0.9366 Rationale-Guided Learning for Multimodal Emotion Recognition
RRF (k=60)
0.0328 A computational model implementing subjectivity with the 'Room Theory'. The case of detecting Emotion from Text
0.0323 Emotion Experience, Expression, and Perception: Emotion Analysis on Multimodal Social Media Posts
0.0301 A cross-corpus study on speech emotion recognition
0.0159 Women in ISIS Propaganda: A Natural Language Processing Analysis of Topics and Emotions in a Comparison with Mainstream Religious Group
0.0159 XED: A Multilingual Dataset for Sentiment Analysis and Emotion Detection
Рядки при k=60 і k=1: 9297 5241 9447 375 9360
````

</details>
<!-- /6 -->

## 6. Аналіз і висновки

### Семантика та ключові слова

| Запит | З обох топ-5 у RRF | Лише з BM25 | Лише з векторного |
|---|---:|---:|---:|
| BERT | 0 | 2 | 3 |
| Yann LeCun | 0 | 3 | 2 |
| Емоції в тексті | 2 | 2 | 1 |

**BERT.** Я б обрала BM25. Його перший результат *IsoBN* прямо відповідає запиту. У RRF він другий, хоча має рівно стільки ж балів, як *Scalable Option Learning* — по 1/61. За рівності балів скрипт сортує за номером рядка. Рядок 1322 потрапив вище за 4851 виключно через це правило.

**Yann LeCun.** Перший результат BM25 справді має серед авторів Yann LeCun разом з Anna Dawid. Водночас заголовок стосується енергетичних моделей. Збіг автора перевірила за метаданими. З виводу не видно, які саме слова дали внесок у бал BM25. Для пошуку праць конкретної людини я б спочатку відфільтрувала авторів, а далі ранжувала статті за темою.

**Емоції в тексті.** Обидва методи поставили роботу про Room Theory першою. Її RRF дорівнює 2/61 ≈ 0,0328. Векторний пошук також знайшов набір даних XED на третій позиції. У RRF він п’ятий, а на третю позицію піднялася стаття про розпізнавання емоцій у мовленні. Для запиту саме про текст я б залишила XED вище.

Зміна k з 60 на 1 не змінила порядок п’ятірки в жодному з трьох випадків. RRF зручний тим, що поєднує ранги без порівняння різних шкал BM25 і cosine. Він може підсилити як вдалий збіг, так і спільну помилку. Щоб перевірити, чи поліпшується пошук загалом, я б оцінила релевантність об’єднаного списку без позначок методу і порівняла nDCG@5 на більшій кількості запитів.

### Довжина фрагмента

У 10–15 словах може поміститися назва методу без умов, за яких він працює. У 500 словах можуть змішатися кілька тем, а після токенізації частина тексту може вийти за межі 512 токенів. Для коротких відповідей я б почала з абзаців або кількох речень, а для тематичного пошуку статей — із заголовка й анотації. Оптимальний розмір залежить від того, чи потрібна користувачу окрема теза, чи весь документ.

### Евклідова відстань

Для одиничних векторів маємо

$$
\|x-y\|^2 = \|x\|^2 + \|y\|^2 - 2x\cdot y = 2 - 2\cos(x,y).
$$

Квадратний корінь монотонно зростає. Отже, мінімум L2 відповідає максимуму cosine. Для точного пошуку перехід до euclidean залишає ранжування тим самим, але поріг треба перерахувати. Наприклад, cosine від 0,8 відповідає L2 до приблизно 0,632 або квадрату L2 до 0,4.

### Масштабування

За [лімітами Pinecone Starter](https://docs.pinecone.io/reference/api/database-limits/object-limits) доступні п’ять serverless-індексів у проєкті, 2 ГБ на організацію та регіон AWS us-east-1. Для 10 000 векторів потрібно близько 30,72 МБ лише на значення float32. Для 10 мільйонів це вже 30,72 ГБ без метаданих, індексних структур і фрагментів. Навіть самі вектори перевищують місткість безкоштовного плану.

Для такого обсягу я б зберігала parquet частинами в об’єктному сховищі, кодувала статті пакетами на GPU з контрольними точками й використовувала стабільний arXiv ID з версією. Повні тексти зберігала б окремо. Перед вибором платного сервісу або власного кластера порівняла б вартість завантаження, p95 затримки та Recall@5 на контрольній вибірці.
