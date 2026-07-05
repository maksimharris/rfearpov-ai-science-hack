"""
src/llm/mock_data.py

Локализованные шаблоны и генератор правдоподобного контента для
MockLLMClient (ТЗ v2). Домен строго металлургия + химия (не полимеры/
композиты/биоматериалы). Ответ формируется на языке запроса (ru/en/zh) —
для каждого архетипа механизма есть локализация хотя бы на русском;
представительное подмножество архетипов локализовано также на английский
и китайский (полный перевод всех архетипов на все языки — избыточно для
демо-мока, см. docs/decisions.md).

Никакой сети, никаких вызовов LLM API — только строковые шаблоны и
детерминированная (по seed от problem_id) подстановка.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from models.schemas import Direction


@dataclass(frozen=True)
class VerificationStepTemplate:
    description: str
    required_resources: list[str]
    success_criteria: str
    failure_criteria: str


@dataclass(frozen=True)
class ArchetypeContent:
    key: str
    domain: str  # "metallurgy" | "chemistry"
    mechanism: str
    text_template: str
    assumptions: list[str]
    verification_steps: list[VerificationStepTemplate]


_AGENTS = {
    "ru": {
        "metallurgy": ["ниобий", "титан", "ванадий", "цирконий", "бор", "молибден"],
        "chemistry": ["палладиевый катализатор", "цеолитный катализатор", "имидазолиновый ингибитор", "четвертичную аммониевую соль"],
    },
    "en": {
        "metallurgy": ["niobium", "titanium", "vanadium", "boron"],
        "chemistry": ["a palladium catalyst", "a zeolite catalyst", "an imidazoline-based inhibitor"],
    },
    "zh": {
        "metallurgy": ["铌", "钛", "钒", "硼"],
        "chemistry": ["钯催化剂", "沸石催化剂", "咪唑啉类缓蚀剂"],
    },
}

_METHODS = {
    "ru": {
        "metallurgy": ["газовое азотирование", "закалку ТВЧ", "модифицирование расплава"],
        "chemistry": ["вакуумную дистилляцию", "каталитический крекинг при пониженном давлении", "непрерывное дозирование реагента"],
    },
    "en": {
        "metallurgy": ["gas nitriding", "induction hardening", "melt modification"],
        "chemistry": ["vacuum distillation", "low-pressure catalytic cracking", "continuous reagent dosing"],
    },
    "zh": {
        "metallurgy": ["气体渗氮", "感应淬火", "熔体变质处理"],
        "chemistry": ["真空蒸馏", "低压催化裂化", "连续加注反应剂"],
    },
}

_DIRECTION_VERBS = {
    "ru": {Direction.increase: "повысить", Direction.decrease: "снизить", Direction.stabilize: "стабилизировать"},
    "en": {Direction.increase: "increase", Direction.decrease: "reduce", Direction.stabilize: "stabilize"},
    "zh": {Direction.increase: "提高", Direction.decrease: "降低", Direction.stabilize: "稳定"},
}


def direction_verb(direction: Direction, lang: str) -> str:
    return _DIRECTION_VERBS.get(lang, _DIRECTION_VERBS["ru"]).get(direction, "изменить")


_METALLURGY_KEYWORDS = [
    "сплав", "сталь", "металл", "легирован", "зерно", "термообработ", "закалк",
    "отпуск", "алюмини", "титанов", "чугун", "прокат", "литьё", "литье",
    "alloy", "steel", "metal", "quenching", "tempering", "casting",
    "合金", "钢", "金属", "淬火", "回火", "铸造",
]
_CHEMISTRY_KEYWORDS = [
    "реакц", "катализ", "синтез", "ингибитор", "кислот", "коррози", "растворит",
    "полимер", "реагент",
    "reaction", "catalys", "synthesis", "inhibitor", "acid", "corrosion", "solvent",
    "反应", "催化", "合成", "缓蚀剂", "腐蚀",
]


def classify_domain(*texts: str) -> str:
    combined = " ".join(texts).lower()
    has_metallurgy = any(kw in combined for kw in _METALLURGY_KEYWORDS)
    has_chemistry = any(kw in combined for kw in _CHEMISTRY_KEYWORDS)
    if has_metallurgy and not has_chemistry:
        return "metallurgy"
    if has_chemistry and not has_metallurgy:
        return "chemistry"
    return "mixed"


BASE_SCORES: dict[str, tuple[float, float, float, float]] = {
    "alloying_microadditions": (6.0, 7.0, 7.5, 3.5),
    "heat_treatment_regime": (4.0, 6.5, 8.5, 2.5),
    "surface_treatment_coating": (5.5, 6.0, 6.5, 4.0),
    "grain_refinement": (6.5, 7.0, 6.0, 4.5),
    "composite_reinforcement": (8.0, 7.5, 4.5, 6.5),
    "process_parameter_optimization": (3.5, 5.5, 9.0, 2.0),
    "catalytic_synthesis_optimization": (6.5, 7.5, 6.0, 4.5),
    "corrosion_inhibitor_selection": (5.0, 7.0, 7.5, 3.0),
    "reaction_kinetics_temperature_control": (4.0, 6.0, 8.0, 2.5),
}

_RU: dict[str, ArchetypeContent] = {
    "alloying_microadditions": ArchetypeContent(
        key="alloying_microadditions", domain="metallurgy",
        mechanism="Микролегирование карбидообразующими элементами приводит к дисперсионному упрочнению за счёт выделения наноразмерных карбидов/карбонитридов по границам и внутри зёрен, что тормозит рекристаллизацию и рост зерна.",
        text_template="Введение микродобавок {agent} в состав {target_object} в количестве 0,02-0,08 масс.% позволит {direction_verb} {target_property} за счёт дисперсионного упрочнения и торможения роста зерна.",
        assumptions=["Микродобавки равномерно распределяются в расплаве без сегрегации", "Скорость охлаждения достаточна для формирования дисперсной, а не грубой фазы"],
        verification_steps=[
            VerificationStepTemplate("Изготовить опытную партию {target_object} с добавкой {agent} (2-3 концентрации)", ["ферросплав {agent}", "плавильная печь", "1-2 недели"], "Партия получена без дефектов литья, состав подтверждён спектральным анализом", "Обнаружена сегрегация или недопустимое отклонение состава"),
            VerificationStepTemplate("Провести испытания на {target_property} по стандартной методике", ["испытательный стенд", "500-1000 часов"], "Улучшение {target_property} на целевую величину подтверждено статистически", "Улучшение не достигнуто или в пределах погрешности измерений"),
        ],
    ),
    "heat_treatment_regime": ArchetypeContent(
        key="heat_treatment_regime", domain="metallurgy",
        mechanism="Изменение режима термической обработки изменяет фазовый состав и морфологию структурных составляющих без изменения химического состава.",
        text_template="Оптимизация режима термообработки {target_object} позволит {direction_verb} {target_property} за счёт более полного снятия напряжений и стабилизации структуры.",
        assumptions=["Существующее оборудование термообработки допускает нужный диапазон режимов", "Изменение режима не приводит к недопустимому короблению изделий"],
        verification_steps=[
            VerificationStepTemplate("Провести термообработку опытных образцов {target_object} по 2-3 альтернативным режимам", ["печь термообработки", "партия образцов"], "Микроструктура стабилизирована, остаточные напряжения снижены", "Обнаружены нестабильные фазы или недопустимая деформация"),
            VerificationStepTemplate("Измерить {target_property} на каждой партии и сравнить с базовым режимом", ["измерительное оборудование", "статистическая обработка результатов"], "Целевой режим даёт устойчивое улучшение {target_property}", "Разброс результатов не позволяет выделить лучший режим"),
        ],
    ),
    "surface_treatment_coating": ArchetypeContent(
        key="surface_treatment_coating", domain="metallurgy",
        mechanism="Формирование поверхностного упрочнённого слоя локализует нужное свойство в поверхностной зоне без изменения объёмного состава.",
        text_template="Нанесение поверхностного слоя ({method}) на {target_object} позволит {direction_verb} {target_property} в поверхностной зоне при сохранении вязкой сердцевины.",
        assumptions=["Геометрия изделия допускает равномерную обработку поверхности", "Толщина упрочнённого слоя достаточна для условий эксплуатации"],
        verification_steps=[
            VerificationStepTemplate("Провести {method} на опытной партии {target_object}", ["установка для {method}", "партия образцов", "2-4 недели"], "Толщина и твёрдость слоя соответствуют расчётным", "Слой неравномерен или образуется хрупкая фаза"),
            VerificationStepTemplate("Испытать обработанные образцы на {target_property}", ["стенд для испытаний", "необработанные образцы для сравнения"], "Целевое свойство улучшено относительно необработанных образцов", "Улучшение отсутствует или сопровождается отслаиванием слоя"),
        ],
    ),
    "grain_refinement": ArchetypeContent(
        key="grain_refinement", domain="metallurgy",
        mechanism="Измельчение зерна по механизму Холла-Петча повышает прочностные характеристики без ухудшения пластичности.",
        text_template="Измельчение зёренной структуры {target_object} модифицированием расплава добавкой {agent} позволит {direction_verb} {target_property} по механизму Холла-Петча.",
        assumptions=["Модификатор не образует нежелательных интерметаллидных фаз", "Технология литья позволяет контролировать скорость охлаждения по всему объёму"],
        verification_steps=[
            VerificationStepTemplate("Ввести модификатор {agent} в расплав {target_object} перед разливкой", ["лигатура {agent}", "плавильное оборудование"], "Металлографический анализ подтверждает измельчение зерна", "Размер зерна не изменился или образовались нежелательные фазы"),
            VerificationStepTemplate("Испытать образцы на {target_property} и пластичность", ["разрывная машина", "металлографический микроскоп"], "Одновременно улучшены {target_property} и пластичность", "Улучшение одного показателя происходит за счёт другого сверх допустимого"),
        ],
    ),
    "composite_reinforcement": ArchetypeContent(
        key="composite_reinforcement", domain="metallurgy",
        mechanism="Введение дисперсных упрочняющих частиц формирует композитную структуру с повышенными характеристиками за счёт передачи нагрузки на упрочняющую фазу.",
        text_template="Создание композита на основе {target_object} с дисперсным упрочнением частицами {agent} (2-5 об.%) позволит {direction_verb} {target_property}.",
        assumptions=["Упрочняющие частицы термодинамически стабильны в матрице", "Достигается равномерное распределение частиц без агломерации"],
        verification_steps=[
            VerificationStepTemplate("Изготовить композит {target_object} с {agent} методом порошковой металлургии", ["порошок {agent}", "пресс-форма", "печь спекания"], "Частицы равномерно распределены, отсутствует агломерация", "Обнаружена агломерация частиц или пористость выше нормы"),
            VerificationStepTemplate("Испытать композит на {target_property}", ["испытательный стенд", "образцы сравнения без упрочнения"], "Целевое свойство улучшено относительно немодифицированного материала", "Улучшение не подтверждено или сопровождается охрупчиванием"),
        ],
    ),
    "process_parameter_optimization": ArchetypeContent(
        key="process_parameter_optimization", domain="metallurgy",
        mechanism="Оптимизация технологических параметров процесса без изменения состава и без дополнительных операций.",
        text_template="Корректировка параметров процесса получения {target_object} позволит {direction_verb} {target_property} без изменения состава.",
        assumptions=["Существующая технологическая линия допускает изменение параметров без потери производительности"],
        verification_steps=[
            VerificationStepTemplate("Провести серию опытных партий {target_object} с варьированием параметра процесса", ["технологическая линия", "3-5 опытных партий"], "Найден диапазон параметра, устойчиво улучшающий {target_property}", "Влияние параметра статистически незначимо"),
            VerificationStepTemplate("Закрепить найденный режим на увеличенной партии и проверить повторяемость результата", ["технологическая линия", "повторный прогон 2-3 партии"], "Результат воспроизводится в пределах допустимого разброса", "Результат не воспроизводится на повторных партиях"),
        ],
    ),
    "catalytic_synthesis_optimization": ArchetypeContent(
        key="catalytic_synthesis_optimization", domain="chemistry",
        mechanism="Подбор катализатора и условий реакции повышает селективность и выход целевого продукта за счёт снижения энергии активации конкурирующих побочных путей реакции.",
        text_template="Использование {agent} в процессе синтеза, связанном с {target_object}, позволит {direction_verb} {target_property} за счёт повышения селективности реакции.",
        assumptions=["Катализатор устойчив к каталитическим ядам, присутствующим в сырье", "Побочные продукты не ингибируют катализатор при длительной эксплуатации"],
        verification_steps=[
            VerificationStepTemplate("Провести лабораторный синтез с {agent} при варьировании температуры и давления", ["{agent}", "реактор периодического действия", "хроматограф для анализа продукта"], "Выход и селективность целевого продукта достигают расчётных значений", "Наблюдается дезактивация катализатора или образование нежелательных примесей"),
            VerificationStepTemplate("Оценить стабильность катализатора в 5-10 циклах", ["реактор", "аналитическое оборудование", "2-3 недели"], "Активность катализатора сохраняется в пределах 10% от исходной", "Активность падает более чем на 20% за цикл"),
        ],
    ),
    "corrosion_inhibitor_selection": ArchetypeContent(
        key="corrosion_inhibitor_selection", domain="chemistry",
        mechanism="Ингибитор адсорбируется на поверхности металла, формируя защитный слой, снижающий скорость электрохимической коррозии.",
        text_template="Введение ингибитора на основе {agent} в контактирующую с {target_object} среду позволит {direction_verb} {target_property} за счёт формирования адсорбционного защитного слоя.",
        assumptions=["Ингибитор совместим с рабочей средой и не образует осадков", "Концентрация ингибитора экономически приемлема при непрерывном дозировании"],
        verification_steps=[
            VerificationStepTemplate("Провести весовые испытания коррозии образцов {target_object} с ингибитором и без", ["ингибитор {agent}", "коррозионная камера", "аналитические весы"], "Скорость коррозии снижена на целевую величину относительно контроля", "Значимого снижения скорости коррозии не обнаружено"),
            VerificationStepTemplate("Оценить эффективность ингибитора при повышенной температуре эксплуатации", ["термостат", "электрохимическая ячейка (EIS)"], "Эффективность ингибитора сохраняется в рабочем диапазоне температур", "Эффективность существенно падает при рабочей температуре"),
        ],
    ),
    "reaction_kinetics_temperature_control": ArchetypeContent(
        key="reaction_kinetics_temperature_control", domain="chemistry",
        mechanism="Изменение температурного профиля реакции смещает соотношение скоростей основной и побочных реакций в пользу целевого продукта.",
        text_template="Оптимизация температурного профиля процесса, связанного с {target_object}, позволит {direction_verb} {target_property} без изменения состава реагентов.",
        assumptions=["Существующее оборудование обеспечивает точный контроль температуры в нужном диапазоне", "Изменение температурного профиля не создаёт новых узких мест по теплообмену"],
        verification_steps=[
            VerificationStepTemplate("Провести серию реакций при варьировании температурного профиля", ["термостатируемый реактор", "3-5 температурных профилей"], "Найден профиль, устойчиво улучшающий {target_property}", "Влияние температурного профиля статистически незначимо"),
            VerificationStepTemplate("Проверить воспроизводимость найденного профиля на увеличенном масштабе", ["термостатируемый реактор большего объёма", "2-3 повторных прогона"], "Результат воспроизводится в пределах допустимого разброса", "Результат не воспроизводится при масштабировании"),
        ],
    ),
}

_EN: dict[str, ArchetypeContent] = {
    "alloying_microadditions": ArchetypeContent(
        key="alloying_microadditions", domain="metallurgy",
        mechanism="Microalloying with carbide-forming elements causes precipitation hardening via nanoscale carbide/carbonitride particles at grain boundaries, retarding recrystallization and grain growth.",
        text_template="Adding {agent} to {target_object} at 0.02-0.08 wt% should {direction_verb} {target_property} through precipitation hardening and grain growth retardation.",
        assumptions=["The micro-addition disperses uniformly in the melt without segregation", "Cooling rate is sufficient to form a fine, not coarse, precipitate phase"],
        verification_steps=[
            VerificationStepTemplate("Produce a trial batch of {target_object} with {agent} at 2-3 concentrations", ["{agent} ferroalloy", "melting furnace", "1-2 weeks"], "Batch is defect-free and composition confirmed by spectral analysis", "Segregation or unacceptable composition deviation is found"),
            VerificationStepTemplate("Test {target_property} using the standard method", ["test rig", "500-1000 hours"], "Improvement in {target_property} is statistically confirmed", "No improvement or within measurement error"),
        ],
    ),
    "process_parameter_optimization": ArchetypeContent(
        key="process_parameter_optimization", domain="metallurgy",
        mechanism="Optimizing process parameters without changing composition or adding operations.",
        text_template="Adjusting process parameters for {target_object} should {direction_verb} {target_property} without changing composition.",
        assumptions=["The existing process line allows parameter changes without losing throughput"],
        verification_steps=[
            VerificationStepTemplate("Run a series of trial batches of {target_object} varying one process parameter", ["process line", "3-5 trial batches"], "A parameter range is found that reliably improves {target_property}", "The parameter's effect is not statistically significant"),
            VerificationStepTemplate("Confirm the chosen setting on a larger batch and check repeatability", ["process line", "2-3 repeat runs"], "Result is reproducible within acceptable tolerance", "Result does not reproduce on repeat batches"),
        ],
    ),
    "catalytic_synthesis_optimization": ArchetypeContent(
        key="catalytic_synthesis_optimization", domain="chemistry",
        mechanism="Catalyst and reaction-condition selection improves selectivity and yield by lowering the activation energy of competing side reactions.",
        text_template="Using {agent} in the synthesis process related to {target_object} should {direction_verb} {target_property} by improving reaction selectivity.",
        assumptions=["The catalyst is resistant to poisons present in the feedstock", "By-products do not inhibit the catalyst over extended operation"],
        verification_steps=[
            VerificationStepTemplate("Run lab-scale synthesis with {agent} varying temperature and pressure", ["{agent}", "batch reactor", "chromatograph for product analysis"], "Yield and selectivity reach target values", "Catalyst deactivation or undesired by-products are observed"),
            VerificationStepTemplate("Assess catalyst stability over 5-10 cycles", ["reactor", "analytical equipment", "2-3 weeks"], "Catalyst activity stays within 10% of initial value", "Activity drops more than 20% per cycle"),
        ],
    ),
    "corrosion_inhibitor_selection": ArchetypeContent(
        key="corrosion_inhibitor_selection", domain="chemistry",
        mechanism="The inhibitor adsorbs onto the metal surface, forming a protective layer that reduces electrochemical corrosion rate.",
        text_template="Adding an inhibitor based on {agent} to the medium in contact with {target_object} should {direction_verb} {target_property} via an adsorbed protective layer.",
        assumptions=["The inhibitor is compatible with the process medium and does not precipitate", "The required dosage is economically viable for continuous injection"],
        verification_steps=[
            VerificationStepTemplate("Run weight-loss corrosion tests on {target_object} samples with and without inhibitor", ["{agent}-based inhibitor", "corrosion chamber", "analytical balance"], "Corrosion rate is reduced by the target amount vs. control", "No significant reduction in corrosion rate is observed"),
            VerificationStepTemplate("Assess inhibitor efficiency at elevated operating temperature", ["thermostat", "electrochemical impedance spectroscopy (EIS) cell"], "Inhibitor efficiency is maintained across the operating temperature range", "Efficiency drops substantially at operating temperature"),
        ],
    ),
}

_ZH: dict[str, ArchetypeContent] = {
    "alloying_microadditions": ArchetypeContent(
        key="alloying_microadditions", domain="metallurgy",
        mechanism="添加碳化物形成元素进行微合金化，通过晶界纳米级碳氮化物析出实现沉淀强化，抑制再结晶和晶粒长大。",
        text_template="在{target_object}中添加0.02-0.08 wt%的{agent}，通过沉淀强化和抑制晶粒长大，预计可以{direction_verb}{target_property}。",
        assumptions=["微量添加剂在熔体中均匀分布，不发生偏析", "冷却速率足以形成弥散而非粗大的析出相"],
        verification_steps=[
            VerificationStepTemplate("制备含2-3种{agent}浓度的{target_object}试验批次", ["{agent}合金", "熔炼炉", "1-2周"], "批次无铸造缺陷，光谱分析确认成分符合要求", "发现偏析或成分偏差超出允许范围"),
            VerificationStepTemplate("按标准方法测试{target_property}", ["测试台架", "500-1000小时"], "统计确认{target_property}达到目标改善幅度", "未见改善或改善幅度在测量误差范围内"),
        ],
    ),
    "process_parameter_optimization": ArchetypeContent(
        key="process_parameter_optimization", domain="metallurgy",
        mechanism="在不改变成分、不增加工序的前提下优化工艺参数。",
        text_template="调整{target_object}生产工艺参数，在不改变成分的情况下{direction_verb}{target_property}。",
        assumptions=["现有生产线允许调整参数而不降低产能"],
        verification_steps=[
            VerificationStepTemplate("对{target_object}进行一系列改变单一工艺参数的试验批次", ["生产线", "3-5个试验批次"], "找到能稳定改善{target_property}的参数范围", "该参数的影响在统计上不显著"),
            VerificationStepTemplate("在更大批量下确认所选参数并检验可重复性", ["生产线", "2-3次重复试验"], "结果在允许误差范围内可重复", "重复试验结果不可重现"),
        ],
    ),
    "catalytic_synthesis_optimization": ArchetypeContent(
        key="catalytic_synthesis_optimization", domain="chemistry",
        mechanism="选择合适的催化剂和反应条件，通过降低竞争性副反应的活化能来提高选择性和产率。",
        text_template="在与{target_object}相关的合成工艺中使用{agent}，通过提高反应选择性，预计可以{direction_verb}{target_property}。",
        assumptions=["催化剂对原料中的催化毒物具有抗性", "副产物在长期运行中不会使催化剂失活"],
        verification_steps=[
            VerificationStepTemplate("在实验室规模下使用{agent}进行合成，变化温度和压力", ["{agent}", "间歇式反应釜", "用于产物分析的色谱仪"], "产率和选择性达到预期目标值", "观察到催化剂失活或生成不良副产物"),
            VerificationStepTemplate("评估催化剂在5-10个循环中的稳定性", ["反应釜", "分析设备", "2-3周"], "催化剂活性保持在初始值的10%以内", "每个循环活性下降超过20%"),
        ],
    ),
    "corrosion_inhibitor_selection": ArchetypeContent(
        key="corrosion_inhibitor_selection", domain="chemistry",
        mechanism="缓蚀剂吸附在金属表面，形成保护层，降低电化学腐蚀速率。",
        text_template="在与{target_object}接触的介质中添加基于{agent}的缓蚀剂，通过形成吸附保护层，预计可以{direction_verb}{target_property}。",
        assumptions=["缓蚀剂与工艺介质相容，不产生沉淀", "连续加注所需浓度在经济上可行"],
        verification_steps=[
            VerificationStepTemplate("对添加和未添加缓蚀剂的{target_object}试样进行失重腐蚀试验", ["{agent}基缓蚀剂", "腐蚀试验箱", "分析天平"], "相对对照组，腐蚀速率降低达到目标幅度", "未观察到腐蚀速率显著降低"),
            VerificationStepTemplate("评估缓蚀剂在较高工作温度下的效率", ["恒温装置", "电化学阻抗谱（EIS）电解池"], "缓蚀剂效率在工作温度范围内保持稳定", "在工作温度下效率显著下降"),
        ],
    ),
}

CONTENT_BY_LANG: dict[str, dict[str, ArchetypeContent]] = {"ru": _RU, "en": _EN, "zh": _ZH}


def resolve_lang(lang: str) -> str:
    if lang in CONTENT_BY_LANG:
        return lang
    return "ru"


def make_rng(seed_key: str) -> random.Random:
    return random.Random(seed_key)


def pick_archetypes(rng: random.Random, count: int, lang: str, domain_hint: str = "mixed") -> list[ArchetypeContent]:
    lang = resolve_lang(lang)
    full_pool = list(CONTENT_BY_LANG[lang].values())
    pool = full_pool
    if domain_hint in ("metallurgy", "chemistry"):
        domain_pool = [a for a in full_pool if a.domain == domain_hint]
        if len(domain_pool) >= min(count, 3):
            pool = domain_pool
    pool = list(pool)
    rng.shuffle(pool)
    if count <= len(pool):
        return pool[:count]
    result = list(pool)
    while len(result) < count:
        result.append(rng.choice(pool))
    return result[:count]


def pick_agent(rng: random.Random, lang: str, domain: str) -> str:
    lang_dict = _AGENTS.get(lang, _AGENTS["ru"])
    return rng.choice(lang_dict.get(domain, lang_dict["metallurgy"] + lang_dict["chemistry"]))


def pick_method(rng: random.Random, lang: str, domain: str) -> str:
    lang_dict = _METHODS.get(lang, _METHODS["ru"])
    return rng.choice(lang_dict.get(domain, lang_dict["metallurgy"] + lang_dict["chemistry"]))
