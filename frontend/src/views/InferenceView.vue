<template>
  <div class="inference-view">
    <h2>推理测试</h2>
    
    <!-- 配置区域 -->
    <el-card class="config-card">
      <el-form :inline="true" :model="inferenceForm">
        <el-form-item label="模型">
          <el-select
            v-model="inferenceForm.model"
            placeholder="选择模型"
            style="width: 300px"
            @focus="loadModels"
          >
            <el-option-group label="预训练模型">
              <el-option
                v-for="model in pretrainedModels"
                :key="model.path"
                :label="model.name"
                :value="model.path"
              />
            </el-option-group>
            <el-option-group label="训练好的模型">
              <el-option
                v-for="model in trainedModels"
                :key="model.path"
                :label="model.name"
                :value="model.path"
              />
            </el-option-group>
          </el-select>
        </el-form-item>
        
        <el-form-item label="置信度阈值">
          <el-slider
            v-model="inferenceForm.conf"
            :max="1"
            :step="0.05"
            style="width: 200px"
            show-input
          />
        </el-form-item>
      </el-form>
    </el-card>
    
    <el-row :gutter="20" class="content-row">
      <!-- 左侧：上传图片 -->
      <el-col :span="12">
        <el-card>
          <template #header>
            <span>上传测试图片</span>
          </template>
          
          <el-upload
            ref="uploadRef"
            class="upload-demo"
            drag
            :auto-upload="false"
            :on-change="handleFileChange"
            :show-file-list="false"
            accept=".jpg,.jpeg,.png,.bmp"
          >
            <div v-if="!originalImage">
              <el-icon class="el-icon--upload" size="67"><upload-filled /></el-icon>
              <div class="el-upload__text">
                拖拽图片到这里，或 <em>点击上传</em>
              </div>
              <div class="el-upload__tip">支持 JPG、PNG、BMP 格式</div>
            </div>
            <div v-else class="preview-container">
              <img :src="originalImage" class="preview-image" />
              <el-button
                type="danger"
                size="small"
                class="remove-btn"
                @click.stop="clearImage"
              >
                移除
              </el-button>
            </div>
          </el-upload>
          
          <div v-if="originalImage" style="margin-top: 15px; text-align: center"
          >
            <el-button
              type="primary"
              size="large"
              :loading="inferencing"
              :disabled="!canInference"
              @click="startInference"
            >
              开始推理
            </el-button>
          </div>
        </el-card>
      </el-col>
      
      <!-- 右侧：检测结果 -->
      <el-col :span="12">
        <el-card v-loading="inferencing">
          <template #header>
            <span>检测结果</span>
            <el-tag v-if="result" :type="result.success ? 'success' : 'danger'"
            >
              {{ result.success ? `检测到 ${result.detections.length} 个目标` : '检测失败' }}
            </el-tag>
          </template>
          
          <div v-if="!result" class="result-placeholder"
          >
            <el-empty description="上传图片并点击开始推理" />
          </div>
          
          <div v-else-if="!result.success" class="result-error"
          >
            <el-alert :title="result.message" type="error" show-icon />
          </div>
          
          <div v-else class="result-content">
            <!-- 结果图片 -->
            <div class="result-image-container">
              <img
                v-if="result.image_base64"
                :src="`data:image/jpeg;base64,${result.image_base64}`"
                class="result-image"
              />
            </div>
            
            <!-- 检测结果列表 -->
            <div class="detections-list">
              <h4>检测到的目标:</h4>
              <el-table :data="result.detections" style="width: 100%"
              >
                <el-table-column prop="class_name" label="类别" width="100" />
                <el-table-column label="置信度" width="120"
                >
                  <template #default="scope">
                    <el-progress
                      :percentage="Math.round(scope.row.confidence * 100)"
                      :color="getConfidenceColor(scope.row.confidence)"
                    />
                  </template>
                </el-table-column>
                <el-table-column label="位置 (x, y, w, h)"
                >
                  <template #default="scope">
                    {{ scope.row.bbox.map((v: number) => v.toFixed(1)).join(', ') }}
                  </template>
                </el-table-column>
              </el-table>
            </div>
            
            <!-- 操作按钮 -->
            <div class="result-actions">
              <el-button type="primary" @click="downloadResult"
              >
                <el-icon><Download /></el-icon>
                下载结果
              </el-button>
              <el-button @click="clearResult">重新检测</el-button>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Download } from '@element-plus/icons-vue'
import { getAvailableModels, predictImage } from '@/api/inference'
import type { InferenceResult, AvailableModel, Detection } from '@/api/inference'

// 数据
const models = ref<AvailableModel[]>([])
const inferenceForm = ref({
  model: '',
  conf: 0.25
})
const originalImage = ref<string | null>(null)
const selectedFile = ref<File | null>(null)
const inferencing = ref(false)
const result = ref<InferenceResult | null>(null)
const uploadRef = ref()

// 计算属性
const pretrainedModels = computed(() => {
  return models.value.filter((m) => m.type === 'pretrained')
})

const trainedModels = computed(() => {
  return models.value.filter((m) => m.type === 'trained')
})

const canInference = computed(() => {
  return inferenceForm.value.model && selectedFile.value
})

// 方法
const loadModels = async () => {
  try {
    models.value = await getAvailableModels()
    // 默认选择第一个模型
    const firstModel = models.value[0]
    if (firstModel && !inferenceForm.value.model) {
      inferenceForm.value.model = firstModel.path
    }
  } catch (error) {
    console.error('加载模型列表失败:', error)
    ElMessage.error('加载模型列表失败')
  }
}

const handleFileChange = (uploadFile: any) => {
  const file = uploadFile.raw
  if (!file) return

  // 验证文件类型
  const validTypes = ['image/jpeg', 'image/png', 'image/bmp']
  if (!validTypes.includes(file.type)) {
    ElMessage.error('请上传 JPG、PNG 或 BMP 格式的图片')
    return
  }

  // 验证文件大小 (最大 10MB)
  if (file.size > 10 * 1024 * 1024) {
    ElMessage.error('图片大小不能超过 10MB')
    return
  }

  selectedFile.value = file

  // 显示预览
  const reader = new FileReader()
  reader.onload = (e) => {
    originalImage.value = e.target?.result as string
  }
  reader.readAsDataURL(file)
}

const clearImage = () => {
  originalImage.value = null
  selectedFile.value = null
  result.value = null
  if (uploadRef.value) {
    uploadRef.value.clearFiles()
  }
}

const startInference = async () => {
  if (!selectedFile.value || !inferenceForm.value.model) {
    ElMessage.warning('请选择模型并上传图片')
    return
  }

  inferencing.value = true
  try {
    const inferenceResult = await predictImage(
      inferenceForm.value.model,
      selectedFile.value,
      inferenceForm.value.conf
    )
    result.value = inferenceResult

    if (inferenceResult.success) {
      ElMessage.success(inferenceResult.message)
    } else {
      ElMessage.error(inferenceResult.message)
    }
  } catch (error: any) {
    console.error('推理失败:', error)
    ElMessage.error(error.response?.data?.detail || '推理失败')
  } finally {
    inferencing.value = false
  }
}

const downloadResult = () => {
  if (!result.value?.image_base64) return

  const link = document.createElement('a')
  link.href = `data:image/jpeg;base64,${result.value.image_base64}`
  link.download = `result_${Date.now()}.jpg`
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)

  ElMessage.success('结果图片已下载')
}

const clearResult = () => {
  result.value = null
}

const getConfidenceColor = (confidence: number): string => {
  if (confidence >= 0.8) return '#67c23a'
  if (confidence >= 0.5) return '#e6a23c'
  return '#f56c6c'
}

// 初始化
onMounted(() => {
  loadModels()
})
</script>

<style scoped>
.inference-view {
  max-width: 1400px;
  margin: 0 auto;
}

.config-card {
  margin-bottom: 20px;
}

.content-row {
  margin-top: 20px;
}

.preview-container {
  position: relative;
  display: flex;
  justify-content: center;
  align-items: center;
  padding: 20px;
}

.preview-image {
  max-width: 100%;
  max-height: 400px;
  object-fit: contain;
  border-radius: 8px;
}

.remove-btn {
  position: absolute;
  top: 10px;
  right: 10px;
}

.result-placeholder {
  min-height: 400px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.result-error {
  padding: 20px;
}

.result-content {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.result-image-container {
  text-align: center;
  background-color: #f5f7fa;
  padding: 20px;
  border-radius: 8px;
}

.result-image {
  max-width: 100%;
  max-height: 400px;
  object-fit: contain;
  border-radius: 4px;
}

.detections-list {
  margin-top: 10px;
}

.detections-list h4 {
  margin-bottom: 15px;
  color: #303133;
}

.result-actions {
  display: flex;
  gap: 10px;
  justify-content: center;
  margin-top: 20px;
}
</style>
