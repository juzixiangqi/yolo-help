import request from '@/utils/request'

export interface TrainingConfig {
  model_path: string
  dataset_id: string
  epochs: number
  batch: number
  img_size: number
  workers: number
  patience: number
  device: string
  project: string
}

export interface TrainingMetrics {
  epoch: number
  total_epochs: number
  box_loss: number
  cls_loss: number
  dfl_loss: number
  mAP50: number
  map50_95: number
  precision: number
  recall: number
}

export interface TrainingTask {
  id: string
  model_path: string
  dataset_id: string
  status: string
  metrics: TrainingMetrics
  error_message: string
  created_at: string
  started_at: string
  completed_at: string
}

// 开始训练
export const startTraining = (config: TrainingConfig): Promise<TrainingTask> => {
  return request.post('/api/training/start', config)
}

// 停止训练
export const stopTraining = (taskId: string): Promise<{ message: string }> => {
  return request.post(`/api/training/stop/${taskId}`)
}

// 获取训练状态
export const getTrainingStatus = (taskId: string): Promise<TrainingTask> => {
  return request.get(`/api/training/status/${taskId}`)
}

// 获取所有训练任务
export const getAllTrainingTasks = (): Promise<TrainingTask[]> => {
  return request.get('/api/training/tasks')
}

// 获取正在运行的任务
export const getRunningTask = (): Promise<TrainingTask | null> => {
  return request.get('/api/training/running')
}

// 创建WebSocket连接
export const createTrainingWebSocket = (taskId: string): WebSocket => {
  const wsUrl = `ws://localhost:8000/api/training/ws/${taskId}`
  return new WebSocket(wsUrl)
}
