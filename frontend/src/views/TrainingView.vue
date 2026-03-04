<template>
  <div class="training-view">
    <h2>训练控制台</h2>
    
    <el-row :gutter="20">
      <!-- 左侧：训练配置 -->
      <el-col :span="8">
        <el-card class="config-card">
          <template #header>
            <span>训练配置</span>
          </template>
          
          <el-form :model="trainingForm" label-position="top" :disabled="isRunning"
          >
            <el-form-item label="模型选择">
              <el-select v-model="trainingForm.model_path" placeholder="选择模型">
                <el-option
                  v-for="model in models"
                  :key="model.path"
                  :label="model.name"
                  :value="model.path"
                />
              </el-select>
            </el-form-item>
            
            <el-form-item label="数据集">
              <el-select v-model="trainingForm.dataset_id" placeholder="选择数据集"
              >
                <el-option
                  v-for="dataset in readyDatasets"
                  :key="dataset.id"
                  :label="`${dataset.name} (${dataset.image_count}张)`"
                  :value="dataset.id"
                />
              </el-select>
            </el-form-item>
            
            <el-form-item label="Epochs">
              <el-slider v-model="trainingForm.epochs" :max="500" show-input />
            </el-form-item>
            
            <el-form-item label="Batch Size">
              <el-slider v-model="trainingForm.batch" :max="64" show-input />
            </el-form-item>
            
            <el-form-item label="图片尺寸">
              <el-select v-model="trainingForm.img_size">
                <el-option label="640" :value="640" />
                <el-option label="1280" :value="1280" />
              </el-select>
            </el-form-item>
            
            <el-form-item label="设备">
              <el-select v-model="trainingForm.device">
                <el-option label="自动检测" value="auto" />
                <el-option label="CPU" value="cpu" />
                <el-option label="CUDA" value="cuda" />
              </el-select>
            </el-form-item>
            
            <el-form-item>
              <el-button
                type="primary"
                size="large"
                @click="startTraining"
                :loading="starting"
                :disabled="isRunning || !canStart"
              >
                {{ isRunning ? '训练中...' : '开始训练' }}
              </el-button>
              <el-button
                v-if="isRunning"
                type="danger"
                size="large"
                @click="stopTraining"
                :loading="stopping"
              >
                停止训练
              </el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>
      
      <!-- 右侧：训练监控 -->
      <el-col :span="16">
        <el-card class="monitor-card">
          <template #header>
            <span>训练监控</span>
            <el-tag v-if="currentTask" :type="getStatusType(currentTask.status)"
            >
              {{ getStatusLabel(currentTask.status) }}
            </el-tag>
          </template>
          
          <!-- 指标卡片 -->
          <div class="metrics">
            <div class="metric-item">
              <div class="metric-value">{{ formatMetric(currentMetrics.mAP50) }}</div>
              <div class="metric-label">mAP50</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">{{ formatMetric(currentMetrics.map50_95) }}</div>
              <div class="metric-label">mAP50-95</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">{{ formatMetric(currentMetrics.box_loss) }}</div>
              <div class="metric-label">Box Loss</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">{{ formatMetric(currentMetrics.cls_loss) }}</div>
              <div class="metric-label">CLS Loss</div>
            </div>
          </div>
          
          <!-- 进度条 -->
          <div class="progress-section">
            <div class="progress-info">
              <span>Epoch: {{ currentMetrics.epoch }}/{{ currentMetrics.total_epochs }}</span>
              <span v-if="isRunning">🟢 训练中</span>
            </div>
            <el-progress
              :percentage="progressPercentage"
              :stroke-width="20"
              :status="progressStatus"
            />
          </div>
          
          <!-- 图表 -->
          <div class="chart-section">
            <el-radio-group v-model="chartMetric" size="small" style="margin-bottom: 10px"
            >
              <el-radio-button label="loss">损失</el-radio-button>
              <el-radio-button label="map">mAP</el-radio-button>
            </el-radio-group>
            <v-chart class="chart" :option="chartOption" autoresize />
          </div>
          
          <!-- 错误信息 -->
          <el-alert
            v-if="currentTask?.error_message"
            :title="currentTask.error_message"
            type="error"
            show-icon
            :closable="false"
            style="margin-top: 20px"
          />
        </el-card>
      </el-col>
    </el-row>
    
    <!-- 历史任务列表 -->
    <el-card class="history-card" style="margin-top: 20px">
      <template #header>
        <span>训练历史</span>
      </template>
      
      <el-table :data="taskHistory" style="width: 100%">
        <el-table-column prop="id" label="任务ID" width="280">
          <template #default="scope">
            {{ scope.row.id.substring(0, 8) }}...
          </template>
        </el-table-column>
        <el-table-column prop="model_path" label="模型" min-width="150">
          <template #default="scope">
            {{ getModelName(scope.row.model_path) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" label="状态" width="100">
          <template #default="scope">
            <el-tag :type="getStatusType(scope.row.status)" size="small">
              {{ getStatusLabel(scope.row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="metrics.epoch" label="Epoch" width="100">
          <template #default="scope">
            {{ scope.row.metrics?.epoch || 0 }}/{{ scope.row.metrics?.total_epochs || 0 }}
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="创建时间" width="180">
          <template #default="scope">
            {{ formatDate(scope.row.created_at) }}
          </template>
        </el-table-column>
      </el-table>
      
      <el-empty v-if="taskHistory.length === 0" description="暂无训练记录" />
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted, computed, watch } from 'vue'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, LegendComponent } from 'echarts/components'
import VChart from 'vue-echarts'
import { ElMessage } from 'element-plus'
import { getModels } from '@/api/config'
import { getDatasets } from '@/api/dataset'
import {
  startTraining as apiStartTraining,
  stopTraining as apiStopTraining,
  getRunningTask,
  getAllTrainingTasks,
  createTrainingWebSocket
} from '@/api/training'
import type { Model } from '@/api/config'
import type { Dataset } from '@/api/dataset'
import type { TrainingTask, TrainingConfig, TrainingMetrics } from '@/api/training'

use([CanvasRenderer, LineChart, GridComponent, TooltipComponent, LegendComponent])

// 数据
const models = ref<Model[]>([])
const datasets = ref<Dataset[]>([])
const currentTask = ref<TrainingTask | null>(null)
const taskHistory = ref<TrainingTask[]>([])
const starting = ref(false)
const stopping = ref(false)
const ws = ref<WebSocket | null>(null)
const chartMetric = ref('loss')
const lossHistory = ref<Array<{ epoch: number; box: number; cls: number }>>([])
const mapHistory = ref<Array<{ epoch: number; map50: number; map50_95: number }>>([])

// 表单
const trainingForm = ref<TrainingConfig>({
  model_path: '',
  dataset_id: '',
  epochs: 100,
  batch: 16,
  img_size: 640,
  workers: 8,
  patience: 50,
  device: 'auto',
  project: 'runs/train'
})

// 计算属性
const readyDatasets = computed(() => {
  return datasets.value.filter((d) => d.status === 'ready')
})

const isRunning = computed(() => {
  return currentTask.value?.status === 'running'
})

const canStart = computed(() => {
  return trainingForm.value.model_path && trainingForm.value.dataset_id
})

const currentMetrics = computed((): TrainingMetrics => {
  return (
    currentTask.value?.metrics || {
      epoch: 0,
      total_epochs: trainingForm.value.epochs,
      box_loss: 0,
      cls_loss: 0,
      dfl_loss: 0,
      mAP50: 0,
      map50_95: 0,
      precision: 0,
      recall: 0
    }
  )
})

const progressPercentage = computed(() => {
  if (!currentMetrics.value.total_epochs) return 0
  return Math.round(
    (currentMetrics.value.epoch / currentMetrics.value.total_epochs) * 100
  )
})

const progressStatus = computed(() => {
  if (currentTask.value?.status === 'completed') return 'success'
  if (currentTask.value?.status === 'failed') return 'exception'
  return ''
})

const chartOption = computed(() => {
  if (chartMetric.value === 'loss') {
    return {
      title: { text: '损失曲线' },
      tooltip: { trigger: 'axis' },
      xAxis: { type: 'category', data: lossHistory.value.map((d) => d.epoch) },
      yAxis: { type: 'value' },
      series: [
        { name: 'Box Loss', type: 'line', data: lossHistory.value.map((d) => d.box) },
        { name: 'CLS Loss', type: 'line', data: lossHistory.value.map((d) => d.cls) }
      ]
    }
  } else {
    return {
      title: { text: 'mAP曲线' },
      tooltip: { trigger: 'axis' },
      xAxis: { type: 'category', data: mapHistory.value.map((d) => d.epoch) },
      yAxis: { type: 'value', max: 1 },
      series: [
        { name: 'mAP50', type: 'line', data: mapHistory.value.map((d) => d.map50) },
        { name: 'mAP50-95', type: 'line', data: mapHistory.value.map((d) => d.map50_95) }
      ]
    }
  }
})

// 监听当前任务变化，更新历史数据
watch(
  () => currentTask.value?.metrics,
  (metrics) => {
    if (metrics && metrics.epoch > 0) {
      // 更新损失历史
      const existingLoss = lossHistory.value.find((d) => d.epoch === metrics.epoch)
      if (!existingLoss) {
        lossHistory.value.push({
          epoch: metrics.epoch,
          box: metrics.box_loss,
          cls: metrics.cls_loss
        })
      }

      // 更新mAP历史
      const existingMap = mapHistory.value.find((d) => d.epoch === metrics.epoch)
      if (!existingMap) {
        mapHistory.value.push({
          epoch: metrics.epoch,
          map50: metrics.mAP50,
          map50_95: metrics.map50_95
        })
      }
    }
  },
  { deep: true }
)

// 方法
const loadData = async () => {
  try {
    models.value = await getModels()
    datasets.value = await getDatasets()

    // 设置默认模型
    const firstModel = models.value[0]
    if (firstModel) {
      trainingForm.value.model_path = firstModel.path
    }
  } catch (error) {
    console.error('加载数据失败:', error)
  }
}

const loadHistory = async () => {
  try {
    taskHistory.value = await getAllTrainingTasks()
  } catch (error) {
    console.error('加载历史失败:', error)
  }
}

const checkRunningTask = async () => {
  try {
    const task = await getRunningTask()
    if (task) {
      currentTask.value = task
      connectWebSocket(task.id)
    }
  } catch (error) {
    console.error('检查运行中任务失败:', error)
  }
}

const startTraining = async () => {
  starting.value = true
  try {
    const task = await apiStartTraining(trainingForm.value)
    currentTask.value = task
    lossHistory.value = []
    mapHistory.value = []
    connectWebSocket(task.id)
    ElMessage.success('训练任务已启动')
    loadHistory()
  } catch (error: any) {
    console.error('启动训练失败:', error)
    ElMessage.error(error.response?.data?.detail || '启动训练失败')
  } finally {
    starting.value = false
  }
}

const stopTraining = async () => {
  if (!currentTask.value) return

  stopping.value = true
  try {
    await apiStopTraining(currentTask.value.id)
    ElMessage.success('已发送停止信号')
  } catch (error: any) {
    console.error('停止训练失败:', error)
    ElMessage.error(error.response?.data?.detail || '停止训练失败')
  } finally {
    stopping.value = false
  }
}

const connectWebSocket = (taskId: string) => {
  // 关闭旧连接
  if (ws.value) {
    ws.value.close()
  }

  // 创建新连接
  ws.value = createTrainingWebSocket(taskId)

  ws.value.onopen = () => {
    console.log('WebSocket连接成功')
  }

  ws.value.onmessage = (event) => {
    const data = JSON.parse(event.data)
    if (data.type === 'update') {
      currentTask.value = { ...currentTask.value, ...data.data }
    }
  }

  ws.value.onerror = (error) => {
    console.error('WebSocket错误:', error)
  }

  ws.value.onclose = () => {
    console.log('WebSocket连接关闭')
  }
}

// 辅助函数
const formatMetric = (value: number): string => {
  if (value === undefined || value === null) return '0.000'
  return value.toFixed(3)
}

const formatDate = (dateStr: string): string => {
  if (!dateStr) return ''
  return new Date(dateStr).toLocaleString('zh-CN')
}

const getModelName = (path: string): string => {
  const model = models.value.find((m) => m.path === path)
  return model?.name || path
}

const getStatusType = (status: string): string => {
  const types: Record<string, string> = {
    pending: 'info',
    running: 'warning',
    paused: 'info',
    completed: 'success',
    failed: 'danger',
    stopped: 'danger'
  }
  return types[status] || 'info'
}

const getStatusLabel = (status: string): string => {
  const labels: Record<string, string> = {
    pending: '等待中',
    running: '运行中',
    paused: '已暂停',
    completed: '已完成',
    failed: '失败',
    stopped: '已停止'
  }
  return labels[status] || status
}

// 生命周期
onMounted(() => {
  loadData()
  loadHistory()
  checkRunningTask()
})

onUnmounted(() => {
  if (ws.value) {
    ws.value.close()
  }
})
</script>

<style scoped>
.training-view {
  max-width: 1400px;
  margin: 0 auto;
}

.metrics {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 20px;
  margin-bottom: 30px;
}

.metric-item {
  text-align: center;
  padding: 20px;
  background-color: #f5f7fa;
  border-radius: 8px;
}

.metric-value {
  font-size: 32px;
  font-weight: bold;
  color: #409eff;
}

.metric-label {
  margin-top: 8px;
  color: #606266;
}

.progress-section {
  margin: 30px 0;
}

.progress-info {
  display: flex;
  justify-content: space-between;
  margin-bottom: 10px;
  color: #606266;
}

.chart-section {
  height: 300px;
  margin: 30px 0;
}

.chart {
  width: 100%;
  height: 100%;
}

.history-card {
  min-height: 300px;
}
</style>
