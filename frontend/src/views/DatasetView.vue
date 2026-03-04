<template>
  <div class="dataset-view">
    <h2>数据集管理</h2>
    
    <!-- 上传区域 -->
    <el-card class="upload-section">
      <el-upload
        ref="uploadRef"
        class="upload-area"
        drag
        :http-request="handleUpload"
        :on-success="handleUploadSuccess"
        :on-error="handleUploadError"
        accept=".json"
        :auto-upload="true"
        :show-file-list="false"
      >
        <el-icon class="el-icon--upload" size="67"><upload-filled /></el-icon>
        <div class="el-upload__text">
          拖拽Label Studio JSON文件到这里，或 <em>点击上传</em>
        </div>
        <template #tip>
          <div class="el-upload__tip">
            仅支持从Label Studio导出的JSON格式文件
          </div>
        </template>
      </el-upload>
    </el-card>
    
    <!-- 数据集列表 -->
    <el-card class="dataset-list">
      <template #header>
        <div class="card-header">
          <span>数据集列表 ({{ datasets.length }})</span>
          <el-button type="primary" text :icon="Refresh" @click="refreshDatasets">
            刷新
          </el-button>
        </div>
      </template>
      
      <el-table :data="datasets" style="width: 100%" v-loading="loading">
        <el-table-column prop="name" label="名称" min-width="150" />
        <el-table-column prop="image_count" label="图片数" width="100" align="center" />
        <el-table-column prop="class_count" label="类别数" width="100" align="center" />
        <el-table-column label="类别" min-width="200">
          <template #default="scope">
            <el-tag 
              v-for="cls in scope.row.class_names.slice(0, 3)" 
              :key="cls"
              size="small"
              style="margin-right: 5px"
            >
              {{ cls }}
            </el-tag>
            <el-tag v-if="scope.row.class_names.length > 3" size="small" type="info">
              +{{ scope.row.class_names.length - 3 }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="status" label="状态" width="120" align="center">
          <template #default="scope">
            <el-tag 
              :type="getStatusType(scope.row.status)"
              size="small"
            >
              {{ getStatusLabel(scope.row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="创建时间" width="180" align="center">
          <template #default="scope">
            {{ formatDate(scope.row.created_at) }}
          </template>
        </el-table-column>
        <el-table-column label="操作" width="200" align="center" fixed="right">
          <template #default="scope">
            <el-button 
              v-if="scope.row.status === 'uploaded'" 
              size="small" 
              type="primary"
              :loading="convertingId === scope.row.id"
              @click="convertDataset(scope.row)"
            >
              转换
            </el-button>
            <el-button 
              v-if="scope.row.status === 'ready'" 
              size="small" 
              type="success"
              @click="viewDataset(scope.row)"
            >
              查看
            </el-button>
            <el-button 
              size="small" 
              type="danger"
              @click="deleteDataset(scope.row)"
            >
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      
      <!-- 空状态 -->
      <el-empty v-if="datasets.length === 0 && !loading" description="暂无数据集，请上传" />
    </el-card>
    
    <!-- 转换结果对话框 -->
    <el-dialog v-model="convertDialogVisible" title="转换完成" width="400px">
      <div v-if="convertResult" class="convert-result">
        <p><strong>输出目录:</strong> {{ convertResult.output_path }}</p>
        <p><strong>训练集:</strong> {{ convertResult.train_count }} 张</p>
        <p><strong>验证集:</strong> {{ convertResult.val_count }} 张</p>
      </div>
      <template #footer>
        <el-button @click="convertDialogVisible = false">关闭</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Refresh } from '@element-plus/icons-vue'
import { getDatasets, uploadDataset, convertDataset as apiConvertDataset, deleteDataset as apiDeleteDataset } from '@/api/dataset'
import type { Dataset, ConvertResult } from '@/api/dataset'

const datasets = ref<Dataset[]>([])
const loading = ref(false)
const convertingId = ref('')
const convertDialogVisible = ref(false)
const convertResult = ref<ConvertResult | null>(null)

// 获取数据集列表
const refreshDatasets = async () => {
  loading.value = true
  try {
    datasets.value = await getDatasets()
  } catch (error) {
    console.error('获取数据集失败:', error)
    ElMessage.error('获取数据集列表失败')
  } finally {
    loading.value = false
  }
}

// 处理上传
const handleUpload = async (options: any) => {
  const { file, onSuccess, onError } = options
  
  try {
    const result = await uploadDataset(file)
    onSuccess(result)
  } catch (error) {
    onError(error)
  }
}

const handleUploadSuccess = (response: any) => {
  ElMessage.success(`数据集 "${response.dataset.name}" 上传成功`)
  refreshDatasets()
}

const handleUploadError = (error: any) => {
  console.error('上传失败:', error)
  ElMessage.error('上传失败')
}

// 转换数据集
const convertDataset = async (dataset: Dataset) => {
  convertingId.value = dataset.id
  try {
    const result = await apiConvertDataset(dataset.id)
    convertResult.value = result
    convertDialogVisible.value = true
    ElMessage.success('转换成功')
    refreshDatasets()
  } catch (error: any) {
    console.error('转换失败:', error)
    ElMessage.error(error.response?.data?.detail || '转换失败')
  } finally {
    convertingId.value = ''
  }
}

// 删除数据集
const deleteDataset = async (dataset: Dataset) => {
  try {
    await ElMessageBox.confirm(
      `确定要删除数据集 "${dataset.name}" 吗？此操作不可恢复。`,
      '确认删除',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )
    
    await apiDeleteDataset(dataset.id)
    ElMessage.success('删除成功')
    refreshDatasets()
  } catch (error: any) {
    if (error !== 'cancel') {
      console.error('删除失败:', error)
      ElMessage.error('删除失败')
    }
  }
}

// 查看数据集
const viewDataset = (dataset: Dataset) => {
  ElMessage.info(`数据集路径: ${dataset.id}`)
}

// 状态标签
const getStatusType = (status: string): string => {
  const types: Record<string, string> = {
    'uploaded': 'info',
    'converting': 'warning',
    'ready': 'success',
    'error': 'danger'
  }
  return types[status] || 'info'
}

const getStatusLabel = (status: string): string => {
  const labels: Record<string, string> = {
    'uploaded': '已上传',
    'converting': '转换中',
    'ready': '就绪',
    'error': '错误'
  }
  return labels[status] || status
}

// 格式化日期
const formatDate = (dateStr: string): string => {
  if (!dateStr) return ''
  const date = new Date(dateStr)
  return date.toLocaleString('zh-CN')
}

// 初始化
onMounted(() => {
  refreshDatasets()
})
</script>

<style scoped>
.dataset-view {
  max-width: 1400px;
  margin: 0 auto;
}

.upload-section {
  margin-bottom: 20px;
}

.upload-area {
  width: 100%;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.dataset-list {
  min-height: 400px;
}

.convert-result p {
  margin: 10px 0;
}
</style>
