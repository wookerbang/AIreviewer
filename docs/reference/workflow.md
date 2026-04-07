graph TD
    subgraph 知识库准备
        A[开始] --> B(加载或构建国标知识库);
        B --> C(构建项目知识库);
        C --> D{准备就绪};
    end

    subgraph 主审查流程 (以页为单位)
        D --> E[选择审查图纸页码];
        E --> F[动态生成审查问题];
        F --> G{问题列表};
        G -- 对每个问题 --> H[视觉证据采集];
        G -- 对每个问题 --> I[国标条款检索];
        H --> J[数据整合];
        I --> J;
        J --> K[综合研判与结论生成];
        K --> L{审查结论};
    end

    subgraph 核心工具与模型
        F -- 调用 --> ZhipuAI_GLM4v{GLM-4.5V};
        H -- 调用 --> Qwen_VL{Qwen-VL-Max};
        I -- 调用 --> Chroma_Standards{国标知识库};
        K -- 调用 --> ZhipuAI_GLM4{GLM-4.5};
    end

    L --> M[生成最终报告];
    M --> N[结束];