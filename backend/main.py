"""YOLO训练平台后端服务入口"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="YOLO训练平台API", description="YOLO训练可视化平台后端服务", version="0.1.0"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vue dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "YOLO训练平台API服务运行中"}


@app.get("/api/health")
async def health_check():
    return {"status": "ok"}


# 注册路由
from api import config, dataset, training, inference

app.include_router(config.router)
app.include_router(dataset.router)
app.include_router(training.router)
app.include_router(inference.router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
