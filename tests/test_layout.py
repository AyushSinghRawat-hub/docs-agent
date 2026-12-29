from docs_agent.layout import Cell, page_lines


def words(*rows: tuple[int, list[tuple[int, str]]]) -> list[Cell]:
    """Make words that are 10 high and 5 wide per letter, from (top, [(left, text), ...])."""
    return [Cell(x, x + 5 * len(t), top, top - 10, t) for top, row in rows for x, t in row]


BODY = [
    (100, [(0, "A1"), (100, "5"), (107, "V"), (200, "0.5"), (217, "A")]),
    (85, [(0, "B2"), (100, "9"), (107, "V"), (200, "0.7"), (217, "A")]),
]


def test_words_are_joined_and_columns_kept_apart():
    assert page_lines(words((50, [(200, "49"), (212, "W"), (0, "Input"), (27, "Power")]))) == [
        "Input Power | 49 W"
    ]


def test_small_height_differences_stay_on_one_line():
    assert page_lines([Cell(0, 40, 50, 40, "Weight"), Cell(100, 120, 52, 41, "2 kg")]) == ["Weight | 2 kg"]


def test_header_with_several_lines_is_joined_per_column():
    header = [
        (
            150,
            [
                (0, "Ordering"),
                (42, "information"),
                (99, "for"),
                (116, "all"),
                (133, "models"),
                (165, "of"),
                (177, "2024"),
            ],
        ),
        (130, [(195, "Maximum")]),
        (124, [(0, "Model"), (95, "Voltage")]),
        (117, [(200, "load")]),
    ]
    assert page_lines(words(*header, *BODY))[-2:] == [
        "Model = A1; Voltage = 5 V; Maximum load = 0.5 A",
        "Model = B2; Voltage = 9 V; Maximum load = 0.7 A",
    ]
    assert page_lines(words(*header, *BODY))[0] == "Ordering information for all models of 2024"


def test_footnote_numbers_in_the_header_are_ignored():
    header = words((117, [(0, "Model"), (95, "Voltage"), (200, "Load")]))
    footnote = Cell(150, 153, 118, 114, "1")
    assert page_lines([*header, footnote, *words(*BODY)])[-1] == "Model = B2; Voltage = 9 V; Load = 0.7 A"


def test_first_row_is_the_header_if_it_has_the_same_cells():
    table = words(
        *[(100 - 15 * i, [(0, a), (100, b), (200, c)]) for i, (a, b, c) in enumerate(["Pab", "1xy", "2zw"])]
    )
    assert page_lines(table) == ["P = 1; a = x; b = y", "P = 2; a = z; b = w"]


def test_header_with_a_second_line_in_some_columns():
    header = [(130, [(100, "Output")]), (117, [(0, "Model"), (95, "Voltage"), (200, "Load")])]
    assert page_lines(words(*header, *BODY)) == [
        "Model = A1; Output Voltage = 5 V; Load = 0.5 A",
        "Model = B2; Output Voltage = 9 V; Load = 0.7 A",
    ]


def test_title_in_larger_letters_is_not_part_of_the_header():
    title = Cell(0, 40, 135, 118, "Models")
    header = words((117, [(0, "Model"), (95, "Voltage"), (200, "Load")]))
    assert page_lines([title, *header, *words(*BODY)])[:2] == [
        "Models",
        "Model = A1; Voltage = 5 V; Load = 0.5 A",
    ]


def test_values_are_never_used_as_a_header():
    assert page_lines(words(*BODY)) == ["A1 | 5 V | 0.5 A", "B2 | 9 V | 0.7 A"]


def test_text_after_a_table_is_kept():
    header = (117, [(0, "Model"), (95, "Voltage"), (200, "Load")])
    lines = page_lines(words(header, *BODY, (40, [(0, "The"), (17, "end")])))
    assert lines[1:] == ["Model = B2; Voltage = 9 V; Load = 0.7 A", "The end"]
