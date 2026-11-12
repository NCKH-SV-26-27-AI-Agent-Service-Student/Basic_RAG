import json
from pathlib import Path
from src.api.http_api import app
Path('docs/openapi.json').write_text(json.dumps(app.openapi(),ensure_ascii=False,indent=2),encoding='utf-8')
