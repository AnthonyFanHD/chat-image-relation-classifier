from loguru import logger
import yaml
from pathlib import Path
from typing import List, Dict, Union
from langchain_core.pydantic_v1 import BaseModel, create_model, Field
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from langchain_openai import ChatOpenAI


class GeneralClassifier:
    def __init__(self, llm_configs=None):
        if not llm_configs:
            llm_config_path = Path(__file__).parent.parent / 'configs' / 'global_configs.yaml'
            with open(llm_config_path, 'r') as f:
                self.__llm_configs = yaml.load(f, Loader=yaml.FullLoader).get('LLM')
        else:
            self.__llm_configs = llm_configs
        assert self.__llm_configs, 'Cannot acquire LLM configs from either config file or input.'

        kie_config_path = Path(__file__).parent.parent / 'configs' / 'models' / 'classification.yaml'
        with open(kie_config_path, 'r', encoding='utf-8') as f:
            self.all_models_config = yaml.load(f, Loader=yaml.FullLoader)

        self.prompt_base = Path(__file__).parent.parent / 'prompts' / 'classification'

    def create_llm_instance(self, model_name=None):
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

    def classify_chat_history(self, classify_type, prompt_name, chat_input: List[Dict], **kwargs):
        logger.info(f"[{classify_type}]     Starts to extract key information from chat_input: \n{chat_input}")
        prompt_template = self.prompt_base / f'{prompt_name}.txt'
        with open(prompt_template, 'r', encoding='utf-8') as f:
            prompt_template = f.read()

        classification_model_dict = self.all_models_config.get('Classification', {}).get(classify_type)
        if not classification_model_dict:
            logger.error(f"Failed to retrieve classification_model_dict for CLASSIFICATION: {classify_type}")
            raise Exception(f"Failed to retrieve classification_model_dict for CLASSIFICATION: {classify_type}")

        pydantic_model = self.generate_model(classify_type, classification_model_dict)

        llm_ins = self.create_llm_instance()
        parser = PydanticOutputParser(pydantic_object=pydantic_model)
        retry_parser = OutputFixingParser.from_llm(parser=parser, llm=llm_ins)
        format_instruction = parser.get_format_instructions()
        formatted_messages = "\n".join(
            [f"{msg['sender']}: {msg['content']} 时间：{msg.get('timestamp', 'NAN')}" for msg in chat_input]
        )
        kwargs['format_instruction'] = format_instruction
        kwargs['input_content'] = formatted_messages
        prompt = prompt_template.format(**kwargs)

        res_raw = llm_ins.invoke(prompt)
        res_content = res_raw.content
        answer_instance = retry_parser.parse(res_content)

        mandatory_key_information_list = [i for i in classification_model_dict if
                                          classification_model_dict[i].get("mandatory", False)]

        missing_mandatory_keys = []

        for mandatory_key in mandatory_key_information_list:
            if not getattr(answer_instance, mandatory_key, None):
                missing_mandatory_keys.append(mandatory_key)

        return answer_instance.__dict__, missing_mandatory_keys

    def general_classify(self, classify_type, prompt_name, text, **kwargs):
        logger.info(f"[{classify_type}]     Starts to extract key information from input: \n{text}")
        prompt_template = self.prompt_base / f'{prompt_name}.txt'
        with open(prompt_template, 'r', encoding='utf-8') as f:
            prompt_template = f.read()

        classification_model_dict = self.all_models_config.get('Classification', {}).get(classify_type)
        if not classification_model_dict:
            logger.error(f"Failed to retrieve classification_model_dict for CLASSIFICATION: {classify_type}")
            raise Exception(f"Failed to retrieve classification_model_dict for CLASSIFICATION: {classify_type}")

        pydantic_model = self.generate_model(classify_type, classification_model_dict)

        llm_ins = self.create_llm_instance()
        parser = PydanticOutputParser(pydantic_object=pydantic_model)
        retry_parser = OutputFixingParser.from_llm(parser=parser, llm=llm_ins)
        format_instruction = parser.get_format_instructions()
        kwargs['format_instruction'] = format_instruction
        kwargs['input_content'] = text
        prompt = prompt_template.format(**kwargs)

        res_raw = llm_ins.invoke(prompt)
        res_content = res_raw.content
        answer_instance = retry_parser.parse(res_content)

        mandatory_key_information_list = [i for i in classification_model_dict if
                                          classification_model_dict[i].get("mandatory", False)]

        missing_mandatory_keys = []

        for mandatory_key in mandatory_key_information_list:
            if not getattr(answer_instance, mandatory_key, None):
                missing_mandatory_keys.append(mandatory_key)

        return answer_instance.__dict__, missing_mandatory_keys

    def classify(self, classify_type, prompt_name, input, **kwargs):
        if isinstance(input, str):
            return self.general_classify(classify_type, prompt_name, input, **kwargs)
        elif isinstance(input, list):
            return self.classify_chat_history(classify_type, prompt_name, input, **kwargs)
        else:
            logger.error(f"Input not valid. type: {type(input)}")
            return {}, list()

