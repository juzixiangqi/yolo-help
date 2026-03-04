<template>
  <el-container class="main-layout">
    <el-header class="header">
      <div class="logo">
        <el-icon size="24"><Monitor /></el-icon>
        <span>YOLO-Help</span>
      </div>
      <el-menu
        :default-active="activeMenu"
        class="nav-menu"
        mode="horizontal"
        router
        background-color="#409eff"
        text-color="#fff"
        active-text-color="#ffd04b"
      >
        <el-menu-item index="/">仪表盘</el-menu-item>
        <el-menu-item index="/dataset">数据集</el-menu-item>
        <el-menu-item index="/training">训练</el-menu-item>
        <el-menu-item index="/inference">推理测试</el-menu-item>
      </el-menu>
    </el-header>
    
    <el-main class="main-content">
      <router-view />
    </el-main>
    
    <el-footer class="footer">
      YOLO训练可视化平台 v0.1.0
    </el-footer>
  </el-container>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()
const activeMenu = computed(() => route.path)
</script>

<style scoped>
.main-layout {
  min-height: 100vh;
}

.header {
  display: flex;
  align-items: center;
  padding: 0 20px;
  background-color: #409eff;
}

.logo {
  display: flex;
  align-items: center;
  gap: 10px;
  color: white;
  font-size: 20px;
  font-weight: bold;
  margin-right: 40px;
}

.nav-menu {
  flex: 1;
  border-bottom: none;
}

.main-content {
  background-color: #f5f7fa;
  padding: 20px;
}

.footer {
  text-align: center;
  color: #909399;
  background-color: #fff;
  border-top: 1px solid #e4e7ed;
}
</style>
