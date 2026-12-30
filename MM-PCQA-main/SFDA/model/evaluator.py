"""统一的 MM-PCQA-SFDA 模型入口。"""

from .multimodal_pcqa import MM_PCQAnet, load_legacy_state_dict

__all__ = ['MM_PCQAnet', 'load_legacy_state_dict']
