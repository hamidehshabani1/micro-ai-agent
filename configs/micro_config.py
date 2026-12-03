from dataclasses import dataclass

@dataclass
class MicroConfig:
    # مشخصات واژگان و طول متن
    vocab_size: int = 8192       # تعداد توکن‌های دیکشنری مدل
    max_seq_len: int = 256       # حداکثر طول جمله‌ای که مدل در یک لحظه می‌بیند
    
    # ابعاد معماری ترنسفورمر (مدل ~10M پارامتر برای فاز ۱)
    d_model: int = 256           # ابعاد بردار هر توکن
    n_layers: int = 6            # تعداد بلوک‌های ترنسفورمر
    n_heads: int = 8             # تعداد هدهای مکانیزم توجه (Attention)
    d_ff: int = 768              # ابعاد لایه مخفی FeedForward
    
    # تنظیمات پایداری و آموزش
    dropout: float = 0.1         # جلوگیری از Overfitting
    norm_eps: float = 1e-6       # جلوگیری از تقسیم بر صفر در RMSNorm
    rope_theta: float = 10000.0  # پایه فرکانس برای RoPE (کدگذاری موقعیت)
    
    # تنظیمات آموزش (Training)
    batch_size: int = 16
    learning_rate: float = 3e-4
    max_steps: int = 2000
    device: str = "cpu"