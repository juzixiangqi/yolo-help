import request from '@/utils/request'

export interface Dataset {
  id: string
  name: string
  image_count: number
  class_count: number
  class_names: string[]
  status: string
  created_at: string
}

export interface ConvertResult {
  message: string
  output_path: string
  train_count: number
  val_count: number
}

// 获取所有数据集
export const getDatasets = (): Promise<Dataset[]> => {
  return request.get('/api/datasets')
}

// 上传数据集
export const uploadDataset = (file: File): Promise<any> => {
  const formData = new FormData()
  formData.append('file', file)
  return request.post('/api/datasets/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data'
    }
  })
}

// 转换数据集
export const convertDataset = (datasetId: string, split: number = 0.8): Promise<ConvertResult> => {
  return request.post('/api/datasets/convert', {
    dataset_id: datasetId,
    split
  })
}

// 删除数据集
export const deleteDataset = (datasetId: string): Promise<any> => {
  return request.delete(`/api/datasets/${datasetId}`)
}
