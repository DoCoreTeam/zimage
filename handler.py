"""
RunPod Serverless Handler for Z-Image-Turbo Model
모델은 전역 변수로 로드하여 Cold Start 이후 빠른 응답을 보장합니다.
"""

import runpod
import torch
from diffusers import DiffusionPipeline
from io import BytesIO
import base64
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 전역 변수로 모델 파이프라인 저장 (Cold Start 최적화)
pipeline = None


def initialize_model():
    """
    모델을 전역 변수로 로드합니다.
    Cold Start 시 한 번만 실행되고, 이후 요청에서는 재사용됩니다.
    """
    global pipeline
    
    if pipeline is not None:
        logger.info("모델이 이미 로드되어 있습니다.")
        return
    
    try:
        logger.info("Z-Image-Turbo 모델 로딩 시작...")
        
        # FP16(반정밀도)로 모델 로드하여 속도 및 메모리 최적화
        pipeline = DiffusionPipeline.from_pretrained(
            "prunaai/z-image-turbo",
            torch_dtype=torch.float16,  # FP16 사용
            device_map="auto"  # GPU 자동 할당
        )
        
        # 모델을 GPU로 이동
        if torch.cuda.is_available():
            pipeline = pipeline.to("cuda")
            logger.info(f"모델이 GPU {torch.cuda.get_device_name(0)}에 로드되었습니다.")
        else:
            logger.warning("CUDA를 사용할 수 없습니다. CPU 모드로 실행됩니다.")
        
        # 메모리 최적화를 위한 설정
        pipeline.enable_attention_slicing()
        pipeline.enable_vae_slicing()
        
        logger.info("모델 로딩 완료!")
        
    except Exception as e:
        logger.error(f"모델 로딩 중 오류 발생: {str(e)}")
        raise


def generate_image(prompt: str, num_inference_steps: int = 4, guidance_scale: float = 0.0) -> str:
    """
    프롬프트를 받아 이미지를 생성하고 Base64 문자열로 변환합니다.
    
    Args:
        prompt: 이미지 생성 프롬프트
        num_inference_steps: 추론 스텝 수 (기본값: 4, Turbo 모델 특성)
        guidance_scale: 가이던스 스케일 (기본값: 0.0, Turbo 모델 특성)
    
    Returns:
        Base64로 인코딩된 이미지 문자열
    """
    global pipeline
    
    if pipeline is None:
        raise RuntimeError("모델이 초기화되지 않았습니다.")
    
    try:
        logger.info(f"이미지 생성 시작: '{prompt}'")
        
        # 이미지 생성
        with torch.inference_mode():  # 메모리 최적화
            image = pipeline(
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            ).images[0]
        
        # PIL Image를 Base64 문자열로 변환
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        
        logger.info("이미지 생성 완료")
        
        return image_base64
        
    except Exception as e:
        logger.error(f"이미지 생성 중 오류 발생: {str(e)}")
        raise


def handler(event):
    """
    RunPod Serverless 핸들러 함수
    
    Args:
        event: RunPod에서 전달되는 이벤트 객체
            - event["input"]["prompt"]: 이미지 생성 프롬프트 (필수)
            - event["input"]["num_inference_steps"]: 추론 스텝 수 (선택, 기본값: 4)
            - event["input"]["guidance_scale"]: 가이던스 스케일 (선택, 기본값: 0.0)
    
    Returns:
        dict: {"image": base64_string} 또는 {"error": error_message}
    """
    try:
        # 입력 검증
        if not event or "input" not in event:
            return {"error": "이벤트에 'input' 필드가 없습니다."}
        
        input_data = event["input"]
        
        if "prompt" not in input_data:
            return {"error": "'prompt' 필드가 필요합니다."}
        
        prompt = input_data["prompt"]
        
        if not prompt or not isinstance(prompt, str):
            return {"error": "'prompt'는 비어있지 않은 문자열이어야 합니다."}
        
        # 선택적 파라미터 추출
        num_inference_steps = input_data.get("num_inference_steps", 4)
        guidance_scale = input_data.get("guidance_scale", 0.0)
        
        # 이미지 생성
        image_base64 = generate_image(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale
        )
        
        return {
            "image": image_base64,
            "prompt": prompt,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale
        }
        
    except Exception as e:
        error_message = f"핸들러 실행 중 오류 발생: {str(e)}"
        logger.error(error_message)
        return {"error": error_message}


# 모델 초기화 (서버 시작 시 실행)
initialize_model()

# RunPod 서버리스 시작
if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
