import paddlehub as hub
from loguru import logger
import yaml
from pathlib import Path
from langchain_core.pydantic_v1 import BaseModel, create_model, Field
from langchain_openai import ChatOpenAI
from typing import List, Dict, Union
import base64
from langchain_core.messages import HumanMessage


class ImageClassifier:
    def __init__(self, vllm_configs):
        if not vllm_configs:
            llm_config_path = Path(__file__).parent.parent / 'configs' / 'global_configs.yaml'
            with open(llm_config_path, 'r') as f:
                self.__llm_configs = yaml.load(f, Loader=yaml.FullLoader).get('VLLM')
        else:
            self.__llm_configs = vllm_configs
        assert self.__llm_configs, 'Cannot acquire LLM configs from either config file or input.'

        self.facial_recognizer = hub.Module(name="ultra_light_fast_generic_face_detector_1mb_640")

        kie_config_path = Path(__file__).parent.parent / 'configs' / 'models' / 'classification.yaml'
        with open(kie_config_path, 'r', encoding='utf-8') as f:
            self.all_models_config = yaml.load(f, Loader=yaml.FullLoader)

        self.prompt_base = Path(__file__).parent.parent / 'prompts' / 'classification'

    def create_vllm_instance(self, model_name=None):
        if not model_name:
            model_name = self.__llm_configs.get('llm_params', {}).get('model_name')

        return ChatOpenAI(temperature=0.95,
                          model=model_name,
                          openai_api_key=self.__llm_configs.get('llm_params', {}).get('api_token'),
                          openai_api_base=self.__llm_configs.get('endpoint'))

    @staticmethod
    def generate_model(model_name: str, fields: dict) -> BaseModel:
        field_definitions = {}
        for field_name, attributes in fields.items():
            field_type = Union[eval(attributes.get('field_type', "str")), None]  # 默认类型为str
            mandatory = attributes.get('mandatory', False)
            description = attributes.get('description', '字面意思')
            options = attributes.get('options', None)
            field_definitions[field_name] = (field_type, Field(description=description,
                                                               mandatory=mandatory,
                                                               options=options))
        if 'reason' not in field_definitions:
            field_definitions['reason'] = (str, Field(description='做出如上选择得原因。Step by step.'))
        return create_model(model_name, **field_definitions)

    def filter_batch(self, images):
        input_dict = {"image": images}

        # execute predict and print the result
        results = self.facial_recognizer.face_detection(data=input_dict)

        todo_images = []
        for res in results:
            file_path = res['path']
            logger.info(f"Examining: {file_path}")
            image_face_recs = res['data']
            if len(image_face_recs) >= 2:
                todo_images.append(res)
            else:
                logger.warning("No facial result recognized. Skipped.")
        return todo_images

    def explain_image(self, image_path):
        vllm_instance = self.create_vllm_instance()
        with open(image_path, 'rb') as img_file:
            img_base = base64.b64encode(img_file.read()).decode('utf-8')
        messages = [
            HumanMessage(content=[
                {"type": "text", "text": "详细描述图中的人在做什么。要包含场景描述、人物描述、背景描述。"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base}"}}
            ])
        ]

        # Invoke the model
        response = vllm_instance.invoke(messages)

        # Print the response
        return response.content
