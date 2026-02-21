from flask import Flask, request, jsonify
from pathlib import Path
import yaml
from loguru import logger
from main import ChatRelationClassificationFlow
from threading import Semaphore

# 假设YAML文件名为config.yaml
yaml_file_path = Path(__file__).parent / 'configs' / 'global_configs.yaml'

# 使用safe_load方法加载YAML文件
with open(yaml_file_path, 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)
PORT = config['WEB']['port']
DEFAULT_STORAGE_PATH = config['WEB']['default_storage_path']

app = Flask(__name__)


ins = ChatRelationClassificationFlow()

# Create a semaphore with a limit of 10 concurrent requests
concurrent_limit = Semaphore(10)


@app.route('/', methods=['GET'])
def heartbeat_check():
    return jsonify({'status': 1}), 200


@app.route('/api/classify_chat_history', methods=['POST'])
def classify_chat_history():
    print("HERE")


@app.route('/api/classify_image_batch', methods=['POST'])
def classify_image_batch():
    print("HERE")


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=False)
