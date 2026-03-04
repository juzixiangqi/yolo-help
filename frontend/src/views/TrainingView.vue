<template>
  <div class="training-view">
    <h2>训练控制台</h2>
    
    <el-row :gutter="20">
      <el-col :span="8">
        <el-card class="config-card">
          <template #header>
            <span>训练配置</span>
          </template>
          
          <el-form :model="trainingForm" label-position="top">
            <el-form-item label="模型选择">
              <el-select v-model="trainingForm.model" placeholder="选择模型">
                <el-option
                  v-for="model in models"
                  :key="model.path"
                  :label="model.name"
                  :value="model.path"
                />
              </el-select>
            </el-form-item>
            
            <el-form-item label="数据集">
              <el-select v-model="trainingForm.dataset" placeholder="选择数据集">
                <el-option label="my_dataset" value="my_dataset" />
              </el-select>
            </el-form-item>
            
            <el-form-item label="Epochs">
              <el-slider v-model="trainingForm.epochs" :max="500" show-input />
            </el-form-item>
            
            <el-form-item label="Batch Size">
              <el-slider v-model="trainingForm.batch" :max="64" show-input />
            </el-form-item>
            
            <el-form-item label="图片尺寸">
              <el-select v-model="trainingForm.imgSize">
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
              <el-button type="primary" size="large" @click="startTraining">
                开始训练
              </el-button>
              <el-button size="large">高级设置</el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>
      
      <el-col :span="16">
        <el-card class="monitor-card">
          <template #header>
            <span>训练监控</span>
          </template>
          
          <div class="metrics">
            <div class="metric-item">
              <div class="metric-value">0.823</div>
              <div class="metric-label">mAP50</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">0.654</div>
              <div class="metric-label">mAP50-95</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">1.234</div>
              <div class="metric-label">Box Loss</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">0.567</div>
              <div class="metric-label">CLS Loss</div>
            </div>
          </div>
          
          <div class="progress-section">
            <div class="progress-info">
              <span>Epoch: 25/100</span>
              <span>预计剩余: 1小时</span>
            </div>
            <el-progress :percentage="25" :stroke-width="20" />
          </div>
          
          <div class="chart-section">
            <v-chart class="chart" :option="chartOption" autoresize />
          </div>
          
          <div class="actions">
            <el-button type="danger">停止</el-button>
            <el-button>暂停</el-button>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, LegendComponent } from 'echarts/components'
import VChart from 'vue-echarts'
import { getModels } from '@/api/config'
import type { Model } from '@/api/config'

use([CanvasRenderer, LineChart, GridComponent, TooltipComponent, LegendComponent])

const models = ref<Model[]>([])

const trainingForm = ref({
  model: '',
  dataset: '',
  epochs: 100,
  batch: 16,
  imgSize: 640,
  device: 'auto'
})

const chartOption = ref({
  title: { text: '训练损失' },
  tooltip: { trigger: 'axis' },
  xAxis: { type: 'category', data: ['1', '10', '20', '30', '40', '50'] },
  yAxis: { type: 'value' },
  series: [
    {
      name: 'Box Loss',
      type: 'line',
      data: [2.5, 2.0, 1.5, 1.3, 1.2, 1.1]
    },
    {
      name: 'CLS Loss',
      type: 'line',
      data: [2.0, 1.5, 1.0, 0.8, 0.6, 0.5]
    }
  ]
})

onMounted(async () => {
  try {
    models.value = await getModels()
    const firstModel = models.value[0]
    if (firstModel) {
      trainingForm.value.model = firstModel.path
    }
  } catch (error) {
    console.error('获取模型列表失败:', error)
  }
})

const startTraining = () => {
  console.log('开始训练:', trainingForm.value)
}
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

.actions {
  display: flex;
  gap: 10px;
  justify-content: center;
}
</style>
