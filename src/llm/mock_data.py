"""
src/llm/mock_data.py

Шаблоны и генератор правдоподобного контента для MockLLMClient.

Тематика жёстко привязана к материаловедению/металлургии (как и просил
заказчик — демо должно выглядеть убедительно для экспертов именно этой
области), но параметризована так, чтобы подставлять реальные
target_object/target_property/direction из TargetProblem и реальные
цитаты из найденных Chunk — итоговый текст не должен быть voidным
"lorem ipsum".

Никакой сети, никаких вызовов LLM API — только строковые шаблоны и
детерминированная/псевдослучайная подстановка (random с фиксируемым seed
по problem_id, чтобы повторный запуск с тем же problem_id был
воспроизводим, но разные problem_id давали разные гипотезы).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from models.schemas import Direction


@dataclass(frozen=True)
class MechanismTemplate:
    """Один "архетип" механизма воздействия на свойство материала."""

    key: str
    mechanism_ru: str
    text_template: str
    justification_template: str
    assumptions: list[str]
    # базовые оценки критериев (0-10), далее слегка варьируются random'ом
    base_novelty: float
    base_business_impact: float
    base_feasibility: float
    base_risk: float


MECHANISM_TEMPLATES: list[MechanismTemplate] = [
    MechanismTemplate(
        key="alloying_microadditions",
        mechanism_ru=(
            "Микролегирование карбидообразующими элементами (Nb, Ti, V) приводит к "
            "дисперсионному упрочнению за счёт выделения наноразмерных карбидов/"
            "карбонитридов по границам и внутри зёрен, что тормозит рекристаллизацию "
            "и рост зерна при нагреве."
        ),
        text_template=(
            "Введение микродобавок {additive} в состав {target_object} в количестве "
            "0,02–0,08 масс.% позволит {direction_verb} {target_property} за счёт "
            "дисперсионного упрочнения и торможения роста зерна при термической "
            "обработке."
        ),
        justification_template=(
            "Источник «{source_title}» ({source_type}, {source_year}) описывает "
            "аналогичный эффект микролегирования на близких по составу сплавах: "
            "«{quote}». Это согласуется с классическим механизмом дисперсионного "
            "упрочнения карбидной/карбонитридной фазой."
        ),
        assumptions=[
            "Микродобавки равномерно распределяются в расплаве без сегрегации",
            "Скорость охлаждения при затвердевании достаточна для формирования "
            "дисперсной, а не грубой карбидной фазы",
        ],
        base_novelty=6.0,
        base_business_impact=7.0,
        base_feasibility=7.5,
        base_risk=3.5,
    ),
    MechanismTemplate(
        key="heat_treatment_regime",
        mechanism_ru=(
            "Изменение режима термической обработки (температура аустенитизации, "
            "скорость охлаждения, температура и время отпуска) изменяет "
            "фазовый состав и морфологию структурных составляющих."
        ),
        text_template=(
            "Оптимизация режима термообработки {target_object} (повышение "
            "температуры отпуска на 30–50°C с увеличением выдержки до 2–3 ч) "
            "позволит {direction_verb} {target_property} за счёт более полного "
            "снятия закалочных напряжений и стабилизации структуры."
        ),
        justification_template=(
            "В «{source_title}» ({source_type}, {source_year}) приведены данные о "
            "влиянии режима отпуска на аналогичные показатели: «{quote}». "
            "Изменение режима термообработки — низкозатратный рычаг, не требующий "
            "изменения состава сырья."
        ),
        assumptions=[
            "Существующее оборудование термообработки допускает нужный диапазон "
            "температур и выдержек",
            "Изменение режима не приводит к недопустимому короблению изделий",
        ],
        base_novelty=4.0,
        base_business_impact=6.5,
        base_feasibility=8.5,
        base_risk=2.5,
    ),
    MechanismTemplate(
        key="surface_treatment_coating",
        mechanism_ru=(
            "Формирование поверхностного упрочнённого слоя (цементация, азотирование, "
            "поверхностная закалка ТВЧ) или защитного покрытия локализует нужное "
            "свойство в поверхностном слое без изменения свойств сердцевины."
        ),
        text_template=(
            "Нанесение поверхностного слоя ({surface_method}) на {target_object} "
            "позволит {direction_verb} {target_property} в поверхностной зоне при "
            "сохранении вязкой сердцевины и без изменения объёмного химического "
            "состава."
        ),
        justification_template=(
            "Согласно «{source_title}» ({source_type}, {source_year}): «{quote}». "
            "Поверхностные методы обычно дают выраженный эффект именно для "
            "поверхностно-чувствительных свойств (износостойкость, усталостная "
            "прочность, коррозионная стойкость)."
        ),
        assumptions=[
            "Геометрия изделия допускает равномерную обработку поверхности",
            "Толщина упрочнённого слоя достаточна для условий эксплуатации",
        ],
        base_novelty=5.5,
        base_business_impact=6.0,
        base_feasibility=6.5,
        base_risk=4.0,
    ),
    MechanismTemplate(
        key="grain_refinement",
        mechanism_ru=(
            "Измельчение зерна (модифицирование расплава, термоциклическая обработка, "
            "интенсивная пластическая деформация) по механизму Холла-Петча повышает "
            "прочностные характеристики без ухудшения пластичности."
        ),
        text_template=(
            "Измельчение зёренной структуры {target_object} (модифицирование расплава "
            "добавками {additive} или термоциклическая обработка) позволит "
            "{direction_verb} {target_property} по механизму Холла-Петча."
        ),
        justification_template=(
            "В «{source_title}» ({source_type}, {source_year}) показана "
            "корреляция размера зерна с рассматриваемым свойством: «{quote}». "
            "Механизм Холла-Петча широко подтверждён для сходных систем сплавов."
        ),
        assumptions=[
            "Модификатор не образует нежелательных интерметаллидных фаз",
            "Технология литья/деформации позволяет контролировать скорость "
            "охлаждения по всему объёму заготовки",
        ],
        base_novelty=6.5,
        base_business_impact=7.0,
        base_feasibility=6.0,
        base_risk=4.5,
    ),
    MechanismTemplate(
        key="composite_reinforcement",
        mechanism_ru=(
            "Введение дисперсных или волокнистых упрочняющих частиц (оксиды, "
            "карбиды, интерметаллиды) формирует композитную структуру с "
            "повышенными характеристиками за счёт передачи нагрузки на "
            "упрочняющую фазу."
        ),
        text_template=(
            "Создание композиционного материала на основе {target_object} с "
            "дисперсным упрочнением частицами {additive} (2–5 об.%) позволит "
            "{direction_verb} {target_property} за счёт эффективной передачи "
            "нагрузки на упрочняющую фазу."
        ),
        justification_template=(
            "«{source_title}» ({source_type}, {source_year}) сообщает о похожем "
            "эффекте дисперсного упрочнения: «{quote}». Требуется, однако, "
            "экспериментальная проверка совместимости фаз и технологичности литья."
        ),
        assumptions=[
            "Упрочняющие частицы термодинамически стабильны в матрице при "
            "рабочих температурах",
            "Достигается равномерное распределение частиц без агломерации",
        ],
        base_novelty=8.0,
        base_business_impact=7.5,
        base_feasibility=4.5,
        base_risk=6.5,
    ),
    MechanismTemplate(
        key="process_parameter_optimization",
        mechanism_ru=(
            "Оптимизация технологических параметров процесса (скорость "
            "деформации, температура обработки давлением, режим кристаллизации) "
            "без изменения состава и без дополнительных операций."
        ),
        text_template=(
            "Корректировка технологических параметров процесса получения "
            "{target_object} (снижение скорости охлаждения при кристаллизации, "
            "контроль температуры деформации) позволит {direction_verb} "
            "{target_property} без изменения химического состава."
        ),
        justification_template=(
            "В «{source_title}» ({source_type}, {source_year}) приведены "
            "экспериментальные данные о чувствительности свойства к "
            "технологическим параметрам: «{quote}». Это самый дешёвый путь "
            "проверки гипотезы, так как не требует изменения сырья."
        ),
        assumptions=[
            "Существующая технологическая линия допускает изменение параметров "
            "процесса в нужном диапазоне без потери производительности",
        ],
        base_novelty=3.5,
        base_business_impact=5.5,
        base_feasibility=9.0,
        base_risk=2.0,
    ),
]

_ADDITIVES = ["Nb", "Ti", "V", "Zr", "B", "редкоземельные металлы (РЗМ)", "Mo", "W"]
_SURFACE_METHODS = [
    "газовое азотирование",
    "цементация с последующей закалкой",
    "поверхностная закалка ТВЧ",
    "ионно-плазменное напыление нитрида титана",
]

_DIRECTION_VERBS = {
    Direction.increase: "повысить",
    Direction.decrease: "снизить",
    Direction.stabilize: "стабилизировать",
}


def direction_verb(direction: Direction) -> str:
    return _DIRECTION_VERBS.get(direction, "изменить")


def make_rng(seed_key: str) -> random.Random:
    """Детерминированный RNG на основе строкового ключа (например, str(problem_id))."""
    return random.Random(seed_key)


def pick_templates(rng: random.Random, count: int) -> list[MechanismTemplate]:
    pool = list(MECHANISM_TEMPLATES)
    rng.shuffle(pool)
    if count <= len(pool):
        return pool[:count]
    # если попросили больше шаблонов, чем есть архетипов — переиспользуем с повтором
    result = list(pool)
    while len(result) < count:
        result.append(rng.choice(pool))
    return result[:count]
