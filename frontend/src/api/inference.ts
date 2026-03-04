import request from '@/utils/request'

export interface Detection {
  class_name: string
  confidence: number
  bbox: number[]
}

export interface InferenceResult {
  success: boolean
  message: string
  detections: Detection[]
  image_base64: string
  inference_time: number
}

export interface AvailableModel {
  name: string
  path: string
  type: 'pretrained' | 'trained'
}

// 获取可用模型列表
export const getAvailableModels = (): Promise<AvailableModel[]> => {
  return request.get('/api/inference/models')
}

// 单图推理
export const predictImage = (
  modelPath: string,
  file: File,
  conf: number = 0.25
): Promise<InferenceResult> => {
  const formData = new FormData()
  formData.append('model_path', modelPath)
  formData.append('conf', conf.toString())
  formData.append('file', file)

  return request.post('/api/inference/predict', formData, {
    headers: {
      'Content-Type': 'multipart/form-data'
    }
  })
}
