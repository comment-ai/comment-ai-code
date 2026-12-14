def test_textnorm_homoglyphs_and_boilerplate():
    from vkcity.textnorm import normalize
    assert normalize("Βcтpeчaeмcя c мужчинoй") == "встречаемся с мужчиной"
    assert normalize("iPhone max") == "iphone max"          # чисто латинские слова не трогаем
    out = normalize("Ремонт двора. Мы теперь и в Max: max.ru/x Фото: ivanov")
    assert "max" not in out and "ivanov" not in out and "ремонт двора" in out
    assert normalize("В [https://vk.com/a|библиотеке] ждём") == "в библиотеке ждем"
