import json

from modules.classifier import GeneralClassifier
from modules.image_classifier import ImageClassifier
from pathlib import Path
import yaml
from loguru import logger
import tqdm

CONFIG_PATH = Path(__file__).parent / 'configs' / 'global_configs.yaml'
with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config_data = yaml.load(f, Loader=yaml.FullLoader)
LLM_PARAMS = config_data.get('LLM', {})
LLM_ENDPOINT = LLM_PARAMS.get('endpoint')
VLLM_PARAMS = config_data.get('VLLM', {})
VLLM_ENDPOINT = VLLM_PARAMS.get('endpoint')
logger.info(f"LLM_PLATFORM : {LLM_ENDPOINT}")
logger.info(f"LLM_PARAMS: {LLM_PARAMS}")


class ChatRelationClassificationFlow:
    def __init__(self, llm_configs=LLM_PARAMS, vllm_configs=VLLM_PARAMS):
        self.classifier = GeneralClassifier(llm_configs)
        self.image_classifier = ImageClassifier(vllm_configs)

    def chat_single_routine(self, chat_dict, if_debug=True):
        if if_debug:
            logger.info(f"Working on platform: {chat_dict['platform']}. Participants: {chat_dict['participants']}")
        res_dict, missing_params = self.classifier.classify(classify_type='personRelation',
                                                            prompt_name='personRelation',
                                                            input=chat_dict.get('messages'))
        if if_debug:
            logger.info(f"Classification results: {json.dumps(res_dict, indent=2, ensure_ascii=False)}")
        return res_dict.get("relation_name"), res_dict.get("reason"), res_dict.get("possibility")

    def image_single_routine(self, image_path: Path, if_debug=True, if_filter_face=True):
        if if_debug:
            logger.info(f"Working on {image_path}")
        if if_filter_face:
            res = self.image_classifier.filter_batch([image_path])
            logger.debug(res)
            if not res:
                return [], 'No facial', {}
        image_description = self.image_classifier.explain_image(image_path)

        res_dict, missing_params = self.classifier.classify(classify_type='personRelation',
                                                            prompt_name='personRelation',
                                                            input=image_description)
        if if_debug:
            logger.info(f"Image: {image_description}")
        if if_debug:
            logger.info(f"Classification results: {json.dumps(res_dict, indent=2, ensure_ascii=False)}")
        return res_dict.get("relation_name", []), res_dict.get("reason"), res_dict.get("possibility", {})

    def demo(self, demo_file_path: Path):
        with open(demo_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        out = []

        conversations = data['conversations']
        for conversation in tqdm.tqdm(conversations):
            relation, reason, possibilities = self.chat_single_routine(conversation)
            logger.success(f"Relation {relation}, Reason: {reason}")
            out.append([conversation, relation, possibilities, reason])
        with open('demo_output.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=4)
