<template>
  <div class="dashboard">
    <h1>欢迎使用YOLO训练平台</h1>
    
    <p class="description">YOLO自定义训练工具，支持Label Studio预标注和数据转换</p>
    
    <div class="quick-actions">
      <el-card class="action-card" @click="$router.push('/dataset')">
        <el-icon size="48" color="#409eff"><Upload /></el-icon>
        <h3>数据集管理</h3>
        <p>上传和转换Label Studio数据</p>
      </el-card>
      
      <el-card class="action-card" @click="$router.push('/training')">
        <el-icon size="48" color="#67c23a"><VideoPlay /></el-icon>
        <h3>开始训练</h3>
        <p>配置参数并启动模型训练</p>
      </el-card>
      
      <el-card class="action-card" @click="$router.push('/inference')">
        <el-icon size="48" color="#e6a23c"><View /></el-icon>
        <h3>推理测试</h3>
        <p>测试训练好的模型效果</p>
      </el-card>
    </div>
    
    <el-card class="system-status">
      <template #header>
        <span>系统状态</span>
      </template>
      <div class="status-items">
        <div class="status-item">
          <span class="label">API服务:</span>
          <el-tag type="success">运行中</el-tag>
        </div>
        <div class="status-item">
          <span class="label">已配置模型:</span>
          <span>{{ models.length }}个</span>
        </div>
        <div class="status-item">
          <span class="label">版本:</span>
          <span>v0.1.0</span>
        </div>
      </div>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { getModels } from '@/api/config'
import type { Model } from '@/api/config'

const models = ref<Model[]>([])

onMounted(async () => {
  try {
    models.value = await getModels()
  } catch (error) {
    console.error('获取模型列表失败:', error)
  }
})
</script>

<style scoped>
.dashboard {
  max-width: 1200px;
  margin: 0 auto;
}

.description {
  color: #606266;
  margin: 10px 0 30px;
}

.quick-actions {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 20px;
  margin: 30px 0;
}

.action-card {
  cursor: pointer;
  text-align: center;
  padding: 30px 20px;
  transition: transform 0.2s, box-shadow 0.2s;
}

.action-card:hover {
  transform: translateY(-5px);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
}

.action-card h3 {
  margin: 15px 0 10px;
  color: #303133;
}

.action-card p {
  color: #909399;
  margin: 0;
}

.system-status {
  margin-top: 30px;
}

.status-items {
  display: flex;
  gap: 40px;
}

.status-item {
  display: flex;
  align-items: center;
  gap: 10px;
}

.status-item .label {
  color: #606266;
  font-weight: 500;
}
</style>
