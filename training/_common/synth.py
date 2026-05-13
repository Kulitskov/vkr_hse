import hashlib
import random
from dataclasses import dataclass

CATEGORIES = ("society", "economy", "technology", "sports", "entertainment", "science", "other")


@dataclass
class _Topic:
    cluster_id: str
    titles: list[str]
    bodies: list[str]
    category: str
    lang: str


_RU_TOPICS = [
    _Topic(
        "ru-economy-rate",
        [
            "ЦБ повысил ключевую ставку до 17 процентов",
            "Ключевая ставка Банка России выросла на один пункт",
            "Регулятор поднял ставку, чтобы сдержать инфляцию",
        ],
        [
            "Совет директоров Банка России в пятницу повысил ключевую ставку на 100 базисных пунктов до 17 процентов годовых.",
            "Ключевая ставка Банка России вырастет до 17 процентов на фоне ускорения инфляции и ослабления рубля.",
            "Регулятор объяснил решение ростом инфляционных ожиданий и волатильностью валютного курса в последние недели.",
        ],
        "economy",
        "ru",
    ),
    _Topic(
        "ru-economy-stocks",
        [
            "Индекс Мосбиржи закрылся на историческом максимуме",
            "Российский фондовый рынок обновил рекорд",
            "Акции российских компаний выросли третий день подряд",
        ],
        [
            "Индекс Мосбиржи прибавил полтора процента и закрылся на историческом максимуме после публикации данных по инфляции.",
            "Российский фондовый рынок обновил рекорд: бумаги нефтегазового сектора прибавили более двух процентов на торгах в среду.",
            "Третью сессию подряд растут акции крупных российских компаний; объём торгов превысил 90 миллиардов рублей.",
        ],
        "economy",
        "ru",
    ),
    _Topic(
        "ru-sports-derby",
        [
            "Спартак обыграл ЦСКА в московском дерби",
            "Дерби Москвы: Спартак сильнее ЦСКА со счётом 2:1",
            "Спартак победил ЦСКА в матче чемпионата России",
        ],
        [
            "Московский Спартак победил ЦСКА со счётом два один в матче чемпионата России по футболу. Решающий гол был забит на 88-й минуте.",
            "Спартак одержал победу над ЦСКА со счётом 2:1 в матче РПЛ. Болельщики назвали этот матч одним из самых ярких в сезоне.",
            "В матче чемпионата России Спартак переиграл ЦСКА. На стадионе был аншлаг, болельщики гостей и хозяев устроили перфоманс.",
        ],
        "sports",
        "ru",
    ),
    _Topic(
        "ru-sports-olympic",
        [
            "Олимпиада-2026 официально открылась в Милане",
            "Церемония открытия Зимней Олимпиады прошла в Италии",
            "В Милане стартовали зимние Олимпийские игры",
        ],
        [
            "Зимние Олимпийские игры 2026 года официально открылись в Милане; десятки тысяч зрителей пришли на церемонию открытия.",
            "Церемония открытия зимней Олимпиады прошла в Милане. На стадионе San Siro собрались гости со всего мира.",
            "В Италии стартовали зимние Олимпийские игры. Россияне выступят под нейтральным флагом.",
        ],
        "sports",
        "ru",
    ),
    _Topic(
        "ru-tech-iphone",
        [
            "Apple представила iPhone 17 Pro",
            "Новый iPhone 17 Pro получил титановый корпус",
            "Apple показала смартфон iPhone 17 Pro с чипом A19",
        ],
        [
            "Компания Apple официально представила iPhone 17 Pro с титановым корпусом и чипом A19. Цена начинается с 1099 долларов.",
            "Новый iPhone 17 Pro получил переработанный модуль камеры и улучшенный процессор A19; продажи стартуют в сентябре.",
            "Apple показала смартфон iPhone 17 Pro: главные особенности — новый чип A19 и облегчённый титановый корпус.",
        ],
        "technology",
        "ru",
    ),
    _Topic(
        "ru-tech-ai",
        [
            "Нейросеть научилась писать код на нескольких языках",
            "Стартап представил универсальный ИИ-ассистент для разработчиков",
            "Большие языковые модели всё чаще используют программисты",
        ],
        [
            "Команда исследователей представила нейросеть, которая пишет код сразу на нескольких языках программирования и проходит технические собеседования.",
            "Стартап представил универсального ИИ-ассистента для разработчиков; модель работает с Python, JavaScript и Go.",
            "Большие языковые модели всё чаще применяются программистами: согласно опросу, ими пользуется более 70 процентов разработчиков.",
        ],
        "technology",
        "ru",
    ),
    _Topic(
        "ru-science-mars",
        [
            "Учёные нашли следы воды под поверхностью Марса",
            "Новые данные NASA указывают на жидкую воду на Марсе",
            "Под поверхностью Марса обнаружили признаки жидкой воды",
        ],
        [
            "Учёные NASA сообщили о новых свидетельствах присутствия жидкой воды под поверхностью Марса по данным радара космического аппарата.",
            "Новые данные с орбитального аппарата указывают на наличие подповерхностной воды в районе южного полюса Марса.",
            "Под поверхностью Марса обнаружили признаки жидкой воды; результаты опубликованы в журнале Nature Astronomy.",
        ],
        "science",
        "ru",
    ),
    _Topic(
        "ru-science-cancer",
        [
            "Российские учёные разработали новый метод диагностики рака",
            "Новая методика диагностики онкологии прошла клинические испытания",
            "Метод раннего обнаружения опухолей показал высокую точность",
        ],
        [
            "Российские учёные разработали новый метод ранней диагностики рака на основе анализа крови; точность превысила 90 процентов.",
            "Новая методика диагностики онкологии прошла клинические испытания в нескольких ведущих медицинских центрах страны.",
            "Метод раннего обнаружения опухолей показал высокую точность на выборке более чем из тысячи пациентов.",
        ],
        "science",
        "ru",
    ),
    _Topic(
        "ru-society-election",
        [
            "В стране прошли парламентские выборы",
            "ЦИК объявил итоги выборов в парламент",
            "Парламентские выборы завершились победой правящей партии",
        ],
        [
            "В стране прошли парламентские выборы; явка составила около 60 процентов, по данным избирательной комиссии.",
            "Центральная избирательная комиссия объявила итоги выборов в парламент; правящая партия получила большинство мест.",
            "Парламентские выборы завершились победой правящей партии; оппозиция оспаривает результаты в нескольких регионах.",
        ],
        "society",
        "ru",
    ),
    _Topic(
        "ru-society-protest",
        [
            "Тысячи людей вышли на митинг в столице",
            "В центре города прошла массовая акция протеста",
            "Митингующие потребовали отставки правительства",
        ],
        [
            "Тысячи людей вышли на митинг в столице; полиция оценила число участников в десять тысяч человек.",
            "В центре города прошла массовая акция протеста против повышения цен на топливо.",
            "Митингующие потребовали отставки правительства и проведения досрочных выборов.",
        ],
        "society",
        "ru",
    ),
    _Topic(
        "ru-entertainment-movie",
        [
            "Новый фильм Кристофера Нолана возглавил прокат",
            "Триллер Нолана собрал рекордную кассу за уикенд",
            "Картина известного режиссёра стала хитом проката",
        ],
        [
            "Новый фильм Кристофера Нолана возглавил мировой прокат; за уикенд лента собрала более 200 миллионов долларов.",
            "Триллер режиссёра показал рекордные сборы за первый уикенд проката в Северной Америке.",
            "Картина известного режиссёра стала хитом проката и получила высокие оценки критиков.",
        ],
        "entertainment",
        "ru",
    ),
    _Topic(
        "ru-entertainment-music",
        [
            "На музыкальном фестивале выступили звёзды российской эстрады",
            "Концерт собрал десятки тысяч зрителей",
            "В рамках фестиваля прошли выступления популярных артистов",
        ],
        [
            "На музыкальном фестивале выступили ведущие звёзды российской эстрады; программа продлилась три дня.",
            "Концерт собрал десятки тысяч зрителей; организаторы заявили о рекордной посещаемости.",
            "В рамках фестиваля прошли выступления популярных артистов из разных стран и музыкальных направлений.",
        ],
        "entertainment",
        "ru",
    ),
    _Topic(
        "ru-other-weather",
        [
            "Сильный снегопад прошёл в Москве",
            "В столице ожидаются метель и сильный ветер",
            "Снегопад привёл к перебоям в работе аэропортов",
        ],
        [
            "Сильный снегопад прошёл в Москве; высота снежного покрова за сутки увеличилась на 15 сантиметров.",
            "В столице ожидаются метель и сильный ветер; коммунальные службы переведены на усиленный режим работы.",
            "Снегопад привёл к перебоям в работе аэропортов; задержано более ста авиарейсов.",
        ],
        "other",
        "ru",
    ),
]


_EN_TOPICS = [
    _Topic(
        "en-economy-fed",
        [
            "Federal Reserve raises interest rates by quarter point",
            "Fed lifts benchmark rate amid persistent inflation",
            "US central bank tightens monetary policy again",
        ],
        [
            "The Federal Reserve raised its benchmark interest rate by 25 basis points on Wednesday, citing persistent inflation pressures.",
            "The US central bank tightened monetary policy again, signalling more hikes might follow if inflation does not cool.",
            "Fed lifted the federal funds rate to a new range; markets reacted with a modest decline in the major indices.",
        ],
        "economy",
        "en",
    ),
    _Topic(
        "en-economy-stocks",
        [
            "Wall Street closes at record highs on tech rally",
            "S&P 500 hits new record as inflation cools",
            "Stocks surge as cooler inflation data lifts sentiment",
        ],
        [
            "Wall Street closed at record highs on Friday, with the S&P 500 up 1.2% as investors cheered cooler-than-expected inflation data.",
            "Major US indices closed at fresh records, with the Dow Jones gaining 350 points after the latest CPI reading.",
            "Stocks surged as cooler inflation data lifted sentiment; technology shares led the rally.",
        ],
        "economy",
        "en",
    ),
    _Topic(
        "en-sports-football",
        [
            "Manchester City wins Premier League title",
            "City crowned champions after 2-1 victory",
            "Premier League trophy goes to Manchester City",
        ],
        [
            "Manchester City won the Premier League title for the fourth consecutive season after defeating West Ham 2-1 on the final day.",
            "City were crowned champions after a 2-1 victory at home; the manager praised the squad for their consistency.",
            "The Premier League trophy went to Manchester City; the club's captain lifted the silverware in front of home fans.",
        ],
        "sports",
        "en",
    ),
    _Topic(
        "en-sports-tennis",
        [
            "Djokovic wins Wimbledon for record 25th Grand Slam",
            "Tennis legend claims another Grand Slam title",
            "Djokovic beats Alcaraz in five-set Wimbledon final",
        ],
        [
            "Novak Djokovic won Wimbledon for a record-extending 25th Grand Slam title after a five-set thriller in the final.",
            "The tennis legend claimed another Grand Slam title; he becomes the oldest male singles champion in Wimbledon history.",
            "Djokovic beat Alcaraz in a five-set Wimbledon final that lasted nearly five hours.",
        ],
        "sports",
        "en",
    ),
    _Topic(
        "en-tech-iphone",
        [
            "Apple unveils iPhone 17 Pro with A19 chip",
            "New iPhone 17 Pro features titanium frame and A19",
            "Apple announces redesigned iPhone with new processor",
        ],
        [
            "Apple announced the iPhone 17 Pro on Tuesday, featuring an A19 system-on-chip and a redesigned camera array.",
            "The new iPhone 17 Pro features a titanium frame and the A19 chip; pricing starts at $1099 in the US.",
            "Apple announced a redesigned iPhone with a new processor; the device goes on sale in late September.",
        ],
        "technology",
        "en",
    ),
    _Topic(
        "en-tech-ai",
        [
            "OpenAI releases new model with improved reasoning",
            "AI startup launches multilingual coding assistant",
            "Large language models pass professional exams",
        ],
        [
            "OpenAI released a new model that shows improved performance on reasoning benchmarks and complex multi-step tasks.",
            "An AI startup launched a multilingual coding assistant that supports more than 30 programming languages out of the box.",
            "Large language models passed several professional exams in independent benchmarks announced this week.",
        ],
        "technology",
        "en",
    ),
    _Topic(
        "en-science-mars",
        [
            "NASA finds new evidence of water on Mars",
            "Mars Reconnaissance Orbiter detects subsurface water",
            "Scientists report liquid water beneath the Martian surface",
        ],
        [
            "NASA scientists reported new evidence of liquid water beneath the Martian surface, drawn from radar measurements.",
            "The Mars Reconnaissance Orbiter detected subsurface water in the southern polar region, according to a new study.",
            "Scientists report liquid water beneath the Martian surface; the findings were published in Nature Astronomy.",
        ],
        "science",
        "en",
    ),
    _Topic(
        "en-science-cancer",
        [
            "New blood test detects early-stage cancer with high accuracy",
            "Researchers develop early cancer screening method",
            "Liquid biopsy shows promise for early cancer detection",
        ],
        [
            "Researchers developed a new blood test that detects early-stage cancer with accuracy exceeding 90 percent.",
            "Researchers developed an early cancer screening method based on circulating tumour DNA in blood plasma.",
            "Liquid biopsy shows promise for early cancer detection; clinical trials enrolled more than a thousand patients.",
        ],
        "science",
        "en",
    ),
    _Topic(
        "en-society-election",
        [
            "Parliamentary elections held across the country",
            "Election commission announces final results",
            "Ruling party wins majority in parliamentary vote",
        ],
        [
            "Parliamentary elections were held across the country; voter turnout reached approximately 60 percent.",
            "The election commission announced the final results; international observers reported no major irregularities.",
            "The ruling party won a majority in the parliamentary vote; the opposition contested results in several regions.",
        ],
        "society",
        "en",
    ),
    _Topic(
        "en-society-protest",
        [
            "Thousands rally in capital against new tax",
            "Mass protest takes place in city centre",
            "Demonstrators demand government resignation",
        ],
        [
            "Thousands rallied in the capital against a newly announced tax; police estimated the crowd at around ten thousand.",
            "A mass protest took place in the city centre against rising fuel prices and the cost of living crisis.",
            "Demonstrators demanded the government's resignation and called for early elections.",
        ],
        "society",
        "en",
    ),
    _Topic(
        "en-entertainment-movie",
        [
            "Nolan thriller tops the global box office",
            "Director's new film breaks opening-weekend record",
            "Christopher Nolan's latest film leads box office",
        ],
        [
            "Christopher Nolan's new thriller topped the global box office, taking more than 200 million dollars over the opening weekend.",
            "The director's new film broke the opening-weekend record for an original release in North America.",
            "Christopher Nolan's latest film led the box office and received strong reviews from critics worldwide.",
        ],
        "entertainment",
        "en",
    ),
    _Topic(
        "en-entertainment-music",
        [
            "Glastonbury festival draws record crowds",
            "Music festival headliners announced for the summer",
            "Pop star sells out world tour in record time",
        ],
        [
            "Glastonbury festival drew record crowds this year; organisers reported the highest attendance in the festival's history.",
            "Music festival headliners were announced for the summer; the line-up includes several Grammy-winning artists.",
            "A pop star sold out a world tour in record time; tickets for additional dates were added within hours.",
        ],
        "entertainment",
        "en",
    ),
    _Topic(
        "en-other-weather",
        [
            "Heavy snowfall hits the northeastern US",
            "Winter storm causes flight cancellations",
            "Blizzard warnings issued across several states",
        ],
        [
            "Heavy snowfall hit the northeastern US; snowdrifts reached up to two feet in some areas overnight.",
            "A winter storm caused widespread flight cancellations; more than five hundred flights were grounded at major airports.",
            "Blizzard warnings were issued across several states; emergency services urged people to stay home.",
        ],
        "other",
        "en",
    ),
]


def _hash_id(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]


def generate(lang, copies_per_topic=4, seed=0):
    rng = random.Random(seed)
    topics = _RU_TOPICS if lang == "ru" else _EN_TOPICS
    rows = []
    for topic in topics:
        for k in range(copies_per_topic):
            title = rng.choice(topic.titles)
            body = rng.choice(topic.bodies)
            row = {
                "id": _hash_id(f"{topic.cluster_id}|{k}|{title}"),
                "title": title,
                "text": body,
                "lang": topic.lang,
                "category": topic.category,
                "cluster_id": topic.cluster_id,
                "is_headline": 1 if k == 0 else 0,
                "gold_headline": topic.titles[0],
            }
            rows.append(row)
    return rows
