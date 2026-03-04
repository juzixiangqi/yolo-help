import request from '@/utils/request'

export interface Model {
  name: string
  path: string
  is_default: boolean
}

export const getModels = (): Promise<Model[]> => {
  return request.get('/api/config/models')
}

export const getAllConfig = () => {
  return request.get('/api/config/all')
}

export const reloadConfig = () => {
  return request.post('/api/config/reload')
}
