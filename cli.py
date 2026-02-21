from main import ChatRelationClassificationFlow
from pathlib import Path


ins = ChatRelationClassificationFlow()
ins.demo(Path('D:\projects\zjlaw_relation\src\chat_examples.json'))
# res = ins.image_single_routine(Path('D:\projects\zjlaw_relation\src\demo_coworkers.png'))
# print(res)

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
#
# test_img_path = ["W:\law\zjlaw_relation\src\demo_coworkers.png","W:\law\zjlaw_relation\src\demo_people.png"]
#
#
# for i in test_img_path:
#     img = mpimg.imread(i)
#
#     plt.figure(figsize=(10,10))
#     plt.imshow(img)
#     plt.axis('off')
#     plt.show()

# import paddlehub as hub
#
# module = hub.Module(name="ultra_light_fast_generic_face_detector_1mb_640")
#
# import cv2
# # 单张脸图片处理
# test_img_path = ["W:\law\zjlaw_relation\src\demo_coworkers.png", "W:\law\zjlaw_relation\src\demo_people.png"]
#
# input_dict = {"image": test_img_path}
#
# # execute predict and print the result
# results = module.face_detection(data=input_dict)
# for result in results:
#     res1 = result['data']
#     print(res1)
# import base64
# from langchain_core.messages import HumanMessage
#
# from langchain_openai import ChatOpenAI
# img_path = "W:\law\zjlaw_relation\src\demo_coworkers.png"
# with open(img_path, 'rb') as img_file:
#     img_base = base64.b64encode(img_file.read()).decode('utf-8')
# # model = ChatOpenAI(temperature=0.95,
# #                    model='glm-4v',
# #                    openai_api_key='<REDACTED_TOKEN>',
# #                    openai_api_base='https://open.bigmodel.cn/api/paas/v4/')
# model = ChatOpenAI(temperature=0.95,
#                    model='qwen-vl',
#                    openai_api_key='<REDACTED_TOKEN>',
#                    openai_api_base='http://127.0.0.1:8000/v1')
# # messages = [
# #     HumanMessage(content=[
# #         {"type": "text", "text": "Describe this image:"},
# #         {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base}"}}
# #     ])
# # ]
# messages = [
#     HumanMessage(content=[
#         {"type": "text", "text": "Describe this image:"},
#         {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base}"}}
#     ])
# ]
#
# # Invoke the model
# response = model.invoke(messages)
#
# # Print the response
# print(response.content)

