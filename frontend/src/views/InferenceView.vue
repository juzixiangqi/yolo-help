<template>
  <div class="inference-view">
    <h2>推理测试</h2>
    
    <el-card class="config-card">
      <el-form :inline="true" :model="inferenceForm">
        <el-form-item label="模型">
          <el-select v-model="inferenceForm.model" placeholder="选择模型">
            <el-option label="runs/train/exp/weights/best.pt" value="exp" />
          </el-select>
        </el-form-item>
        
        <el-form-item label="置信度">
          <el-slider v-model="inferenceForm.conf" :max="1" :step="0.05" style="width: 200px" />
        </el-form-item>
      </el-form>
    </el-card>
    
    <el-row :gutter="20" class="content-row">
      <el-col :span="12">
        <el-card>
          <template #header>
            <span>上传测试图片</span>
          </template>
          <el-upload
            class="upload-demo"
            drag
            action="/api/inference/predict"
            :on-success="handlePredictSuccess"
            accept=".jpg,.jpeg,.png"
          >
            <el-icon class="el-icon--upload" size="67"><upload-filled /></el-icon>
            <div class="el-upload__text">
              拖拽图片到这里，或 <em>点击上传</em>
            </div>
          </el-upload>
        </el-card>
      </el-col>
      
      <el-col :span="12">
        <el-card>
          <template #header>
            <span>检测结果</span>
          </template>
          <div class="result-placeholder">
            <el-empty description="上传图片查看检测结果" />
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'

const inferenceForm = ref({
  model: '',
  conf: 0.25
})

const handlePredictSuccess = (response: any) => {
  console.log('推理结果:', response)
}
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

.result-placeholder {
  min-height: 300px;
  display: flex;
  align-items: center;
  justify-content: center;
}
</style>
