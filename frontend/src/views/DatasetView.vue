<template>
  <div class="dataset-view">
    <h2>数据集管理</h2>
    
    <el-card class="upload-section">
      <el-upload
        class="upload-area"
        drag
        action="/api/datasets/upload"
        :on-success="handleUploadSuccess"
        :on-error="handleUploadError"
        accept=".json"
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
    
    <el-card class="dataset-list">
      <template #header>
        <span>数据集列表</span>
        <el-button class="button" text @click="refreshDatasets">刷新</el-button>
      </template>
      <el-table :data="datasets" style="width: 100%">
        <el-table-column prop="name" label="名称" />
        <el-table-column prop="image_count" label="图片数" />
        <el-table-column prop="class_count" label="类别数" />
        <el-table-column prop="status" label="状态">
          <template #default="scope">
            <el-tag :type="scope.row.status === 'ready' ? 'success' : 'warning'">
              {{ scope.row.status === 'ready' ? '✓ 就绪' : '⏳ 待转换' }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="操作">
          <template #default="scope">
            <el-button 
              v-if="scope.row.status !== 'ready'" 
              size="small" 
              type="primary"
              @click="convertDataset(scope.row)"
            >
              转换
            </el-button>
            <el-button size="small" type="danger">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { ElMessage } from 'element-plus'

const datasets = ref([
  { name: 'my_dataset', image_count: 1234, class_count: 5, status: 'ready' },
  { name: 'new_data', image_count: 567, class_count: 3, status: 'pending' }
])

const handleUploadSuccess = () => {
  ElMessage.success('上传成功')
}

const handleUploadError = () => {
  ElMessage.error('上传失败')
}

const refreshDatasets = () => {
  console.log('刷新数据集列表')
}

const convertDataset = (dataset: any) => {
  console.log('转换数据集:', dataset.name)
}
</script>

<style scoped>
.dataset-view {
  max-width: 1200px;
  margin: 0 auto;
}

.upload-section {
  margin-bottom: 20px;
}

.upload-area {
  width: 100%;
}
</style>
