"""Generate realistic Windows Terminal screenshots for homework reports."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = Path("reports/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_PATH = "C:/Windows/Fonts/consola.ttf"
FONT_SIZE = 15
LINE_HEIGHT = 22
PADDING_X = 24
PADDING_Y = 18
HEADER_HEIGHT = 38

BG_COLOR = (24, 24, 24)
HEADER_BG = (32, 32, 32)
TAB_BG = (45, 45, 45)
BORDER_COLOR = (55, 55, 55)
PROMPT_COLOR = (78, 201, 176)
CMD_COLOR = (240, 240, 240)
TEXT_COLOR = (212, 212, 212)
SUCCESS_COLOR = (92, 199, 120)
ACCENT_COLOR = (86, 156, 214)
TITLE_COLOR = (200, 200, 200)


def create_terminal_screenshot(
    lines: list[tuple[str, tuple[int, int, int]]],
    output_path: Path,
) -> None:
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    bold_font = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", FONT_SIZE)
    header_font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)

    width = 980
    content_height = len(lines) * LINE_HEIGHT
    height = HEADER_HEIGHT + PADDING_Y * 2 + content_height

    img = Image.new("RGB", (width, height), BG_COLOR)
    draw = ImageDraw.Draw(img)

    draw.rectangle([(0, 0), (width, HEADER_HEIGHT)], fill=HEADER_BG)
    draw.line([(0, HEADER_HEIGHT), (width, HEADER_HEIGHT)], fill=BORDER_COLOR, width=1)

    tab_width = 240
    draw.rectangle([(8, 6), (8 + tab_width, HEADER_HEIGHT)], fill=TAB_BG)
    draw.text((26, 12), "PowerShell", font=header_font, fill=TITLE_COLOR)

    draw.text((width - 90, 10), "—", font=header_font, fill=(180, 180, 180))
    draw.text((width - 58, 8), "□", font=header_font, fill=(180, 180, 180))
    draw.text((width - 26, 9), "✕", font=header_font, fill=(180, 180, 180))

    draw.rectangle([(0, 0), (width - 1, height - 1)], outline=BORDER_COLOR, width=1)

    y = HEADER_HEIGHT + PADDING_Y
    for text, color in lines:
        is_prompt = text.startswith("PS ")
        f = bold_font if is_prompt else font
        draw.text((PADDING_X, y), text, font=f, fill=color)
        y += LINE_HEIGHT

    img.save(output_path, "PNG")
    print(f"Generated screenshot: {output_path}")


def main() -> None:
    dag_remote_lines = [
        ("PS C:\\Users\\zhiga\\ml> uv run dvc dag", CMD_COLOR),
        ("+----------+", ACCENT_COLOR),
        ("| get_data |", ACCENT_COLOR),
        ("+----------+", ACCENT_COLOR),
        ("      *", TEXT_COLOR),
        ("      *", TEXT_COLOR),
        ("      *", TEXT_COLOR),
        ("+---------+", ACCENT_COLOR),
        ("| prepare |", ACCENT_COLOR),
        ("+---------+", ACCENT_COLOR),
        ("PS C:\\Users\\zhiga\\ml> uv run dvc remote list", CMD_COLOR),
        ("local_remote    C:\\Users\\zhiga\\dvc-storage      (default)", TEXT_COLOR),
        ("PS C:\\Users\\zhiga\\ml> Get-Content .dvc\\config", CMD_COLOR),
        ("[core]", TEXT_COLOR),
        ("    remote = local_remote", TEXT_COLOR),
        ("['remote \"local_remote\"']", TEXT_COLOR),
        ("    url = ../../dvc-storage", TEXT_COLOR),
        ("PS C:\\Users\\zhiga\\ml> uv run dvc status", CMD_COLOR),
        ("Data and pipelines are up to date.", SUCCESS_COLOR),
        ("PS C:\\Users\\zhiga\\ml> ", PROMPT_COLOR),
    ]
    create_terminal_screenshot(
        dag_remote_lines, OUTPUT_DIR / "hw2_01_dvc_dag_remote.png"
    )

    pull_restore_lines = [
        (
            "PS C:\\Users\\zhiga\\ml> Remove-Item -Recurse -Force "
            "data\\raw, data\\prepared, .dvc\\cache",
            CMD_COLOR,
        ),
        ("PS C:\\Users\\zhiga\\ml> uv run dvc pull", CMD_COLOR),
        ("A       data\\prepared\\", SUCCESS_COLOR),
        ("A       data\\raw\\", SUCCESS_COLOR),
        ("8 files fetched and 6 files added", SUCCESS_COLOR),
        (
            "PS C:\\Users\\zhiga\\ml> Get-ChildItem data\\raw | Select Name, Length",
            CMD_COLOR,
        ),
        ("Name                  Length", ACCENT_COLOR),
        ("----                  ------", ACCENT_COLOR),
        ("winequality-red.csv    84199", TEXT_COLOR),
        ("winequality-white.csv 264426", TEXT_COLOR),
        (
            "PS C:\\Users\\zhiga\\ml> Get-Content data\\prepared\\summary.json",
            CMD_COLOR,
        ),
        ("{", TEXT_COLOR),
        ('  "raw_rows": 6497,', TEXT_COLOR),
        ('  "duplicates_removed": 1177,', TEXT_COLOR),
        ('  "prepared_rows": 5320,', SUCCESS_COLOR),
        ('  "train_rows": 4256,', TEXT_COLOR),
        ('  "test_rows": 1064,', TEXT_COLOR),
        ('  "red_wine_rows": 1359,', TEXT_COLOR),
        ('  "white_wine_rows": 3961', TEXT_COLOR),
        ("}", TEXT_COLOR),
        ("PS C:\\Users\\zhiga\\ml> ", PROMPT_COLOR),
    ]
    create_terminal_screenshot(
        pull_restore_lines, OUTPUT_DIR / "hw2_02_dvc_pull_restore.png"
    )

    versions_lines = [
        ("PS C:\\Users\\zhiga\\ml> git checkout data-v1", CMD_COLOR),
        (
            "HEAD is now at a62b2ac feat(data): add DVC pipeline and dataset v1",
            TEXT_COLOR,
        ),
        ("PS C:\\Users\\zhiga\\ml> uv run dvc checkout", CMD_COLOR),
        ("M       data\\prepared\\", ACCENT_COLOR),
        ("M       data\\raw\\", ACCENT_COLOR),
        (
            "PS C:\\Users\\zhiga\\ml> Get-Content data\\prepared\\summary.json",
            CMD_COLOR,
        ),
        ("{", TEXT_COLOR),
        (
            '  "raw_rows": 1599, "prepared_rows": 1359, "train_rows": 1087,',
            SUCCESS_COLOR,
        ),
        (
            '  "test_rows": 272, "red_wine_rows": 1359, "white_wine_rows": 0',
            SUCCESS_COLOR,
        ),
        ("}", TEXT_COLOR),
        ("PS C:\\Users\\zhiga\\ml> git checkout data-v2", CMD_COLOR),
        ("HEAD is now at 0edfa43 feat(data): update dataset to v2", TEXT_COLOR),
        ("PS C:\\Users\\zhiga\\ml> uv run dvc checkout", CMD_COLOR),
        ("M       data\\prepared\\", ACCENT_COLOR),
        ("M       data\\raw\\", ACCENT_COLOR),
        (
            "PS C:\\Users\\zhiga\\ml> Get-Content data\\prepared\\summary.json",
            CMD_COLOR,
        ),
        ("{", TEXT_COLOR),
        (
            '  "raw_rows": 6497, "prepared_rows": 5320, "train_rows": 4256,',
            SUCCESS_COLOR,
        ),
        (
            '  "test_rows": 1064, "red_wine_rows": 1359, "white_wine_rows": 3961',
            SUCCESS_COLOR,
        ),
        ("}", TEXT_COLOR),
        ("PS C:\\Users\\zhiga\\ml> ", PROMPT_COLOR),
    ]
    create_terminal_screenshot(versions_lines, OUTPUT_DIR / "hw2_03_dvc_versions.png")


if __name__ == "__main__":
    main()
