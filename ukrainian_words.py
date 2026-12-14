import random

# -----------------------------------------------------------------------------
# Literary word lists ("words from books").
# Instead of plain animal/characteristic/profession pools, the words below are
# picked to sound like they come from Ukrainian literature / folk tales:
# heroes and characters, descriptive epithets, and literary roles.
# -----------------------------------------------------------------------------

# Characters / beings you meet in books and folk tales (nouns).
literary_subjects = [
    'козак', 'лицар', 'мандрівник', 'чарівник', 'воїн', 'поет', 'король',
    'принцеса', 'дракон', 'відьма', 'русалка', 'чумак', 'характерник',
    'велетень', 'мудрець', 'літописець', 'менестрель', 'пророк', 'богатир',
    'княгиня', 'цар', 'гетьман', 'отаман', 'пустельник', 'чернець', 'бард',
    'оповідач', 'мрійник', 'блукач', 'вигнанець', 'самітник', 'пілігрим',
    'мольфар', 'ворожбит', 'знахар', 'вістун', 'кобзар', 'лірник', 'бандурист',
    'козаченько', 'отрок', 'дружинник', 'стрілець', 'мисливець', 'керманич',
    'подорожній', 'сказитель', 'провидець', 'чаклун', 'схимник', 'книжник',
    'русич', 'варяг', 'ратник', 'стражник', 'вартовий', 'герольд', 'зброяр',
    'ковтун', 'домовик', 'лісовик', 'водяник', 'мавка', 'перелесник',
]

# Epithets / descriptive adjectives used to colour a character.
literary_characteristics = [
    'шляхетний', 'звитяжний', 'безстрашний', 'вірний', 'мудрий', 'таємничий',
    'загадковий', 'похмурий', 'світлий', 'нескорений', 'незламний', 'гордий',
    'самотній', 'бентежний', 'мрійливий', 'задумливий', 'печальний',
    'романтичний', 'відважний', 'доблесний', 'могутній', 'хоробрий',
    'сміливий', 'непокірний', 'славетний', 'легендарний', 'сивочолий',
    'юний', 'старий', 'вічний', 'мовчазний', 'дивний', 'суворий', 'ласкавий',
    'лагідний', 'буремний', 'грозовий', 'північний', 'степовий', 'лісовий',
    'небесний', 'вогняний', 'крижаний', 'золотий', 'срібний', 'мідний',
    'невидимий', 'забутий', 'прадавній', 'віщий', 'мандрівний', 'зоряний',
    'туманний', 'світанковий', 'сутінковий', 'безсмертний', 'заклятий',
]

# Literary roles / callings (nouns).
literary_roles = [
    'поет', 'літописець', 'менестрель', 'бард', 'оповідач', 'мандрівник',
    'воїн', 'мудрець', 'книжник', 'писар', 'філософ', 'пророк', 'мрійник',
    'лицар', 'чаклун', 'цілитель', 'звіздар', 'алхімік', 'зодчий', 'кобзар',
    'бандурист', 'лірник', 'дяк', 'схимник', 'сказитель', 'провидець',
    'хранитель', 'літун', 'віщун', 'трубадур', 'скальд', 'переписувач',
    'тлумач', 'літератор', 'романіст', 'драматург', 'сценарист', 'казкар',
    'байкар', 'віршувальник', 'співець', 'гусляр', 'дудар', 'сопілкар',
    'мечник', 'списник', 'лучник', 'вершник', 'керманич', 'стерновий',
    'літописець', 'градоначальник', 'воєвода', 'сотник', 'осавул', 'хорунжий',
]

# -----------------------------------------------------------------------------
# Ukrainian -> Latin keyboard mapping (same physical key, QWERTY layout).
# -----------------------------------------------------------------------------
keyboard_layout = {
    'а': 'f', 'б': ',', 'в': 'd', 'г': 'u', 'ґ': '`', 'д': 'l', 'е': 't', 'є': '\'',
    'ж': ';', 'з': 'p', 'и': 'b', 'і': 's', 'ї': ']', 'й': 'q', 'к': 'r', 'л': 'k',
    'м': 'v', 'н': 'y', 'о': 'j', 'п': 'g', 'р': 'h', 'с': 'c', 'т': 'n', 'у': 'e',
    'ф': 'a', 'х': '[', 'ц': 'w', 'ч': 'x', 'ш': 'i', 'щ': 'o', 'ь': 'm', 'ю': '.',
    'я': 'z', 'А': 'F', 'Б': '<', 'В': 'D', 'Г': 'U', 'Ґ': '~', 'Д': 'L', 'Е': 'T',
    'Є': '\"', 'Ж': ':', 'З': 'P', 'И': 'B', 'І': 'S', 'Ї': '}', 'Й': 'Q', 'К': 'R',
    'Л': 'K', 'М': 'V', 'Н': 'Y', 'О': 'J', 'П': 'G', 'Р': 'H', 'С': 'C', 'Т': 'N',
    'У': 'E', 'Ф': 'A', 'Х': '{', 'Ц': 'W', 'Ч': 'X', 'Ш': 'I', 'Щ': 'O', 'Ь': 'M',
    'Ю': '>', 'Я': 'Z'
}


def convert(text):
    """Convert every Ukrainian symbol to its Latin keyboard equivalent."""
    return ''.join(keyboard_layout.get(letter, letter) for letter in text)


# -----------------------------------------------------------------------------
# Generation.
# Same algorithm as before (3 words + keyboard transliteration), but:
#   * words are drawn from the literary pools above;
#   * each row has a fresh literary triple;
#   * the trailing number cycles 1, 2, 3, 1, 2, 3 ... down the rows;
#   * exactly 50 rows are produced.
# -----------------------------------------------------------------------------
TOTAL_ROWS = 50
NUMBER_CYCLE = [1, 2, 3]

lines = []
single_words_lines = []

for row in range(TOTAL_ROWS):
    # Fresh literary triple for every row.
    subject = random.choice(literary_subjects).capitalize()
    characteristic = random.choice(literary_characteristics)
    role = random.choice(literary_roles)

    # Cycle the trailing number 1 -> 2 -> 3 -> 1 -> ...
    number = NUMBER_CYCLE[row % len(NUMBER_CYCLE)]

    phrase = f'{subject} {characteristic} {role}'
    phrase_converted = convert(phrase)

    lines.append(f'{phrase} {number} - {phrase_converted} {number}')
    single_words_lines.append(f'{phrase} {number}')

with open("passwords.txt", "w", encoding="utf-8") as file:
    for line in lines:
        file.write(line + '\n')

with open("passwords_words.txt", "w", encoding="utf-8") as word_file:
    for single_word in single_words_lines:
        word_file.write(single_word + '\n')
