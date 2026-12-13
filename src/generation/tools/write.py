from datetime import datetime

def save_text_file(file_path, content):

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_path = file_path / run_timestamp
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
