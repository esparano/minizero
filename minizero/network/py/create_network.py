from .alphazero_network import AlphaZeroNetwork
from .entity_transformer_network import GalconEntityTransformerNetwork
from .muzero_network import MuZeroNetwork
from .muzero_atari_network import MuZeroAtariNetwork


def create_network(game_name="tietactoe",
                   num_input_channels=4,
                   input_channel_height=3,
                   input_channel_width=3,
                   num_hidden_channels=16,
                   hidden_channel_height=3,
                   hidden_channel_width=3,
                   num_action_feature_channels=1,
                   num_blocks=1,
                   action_size=9,
                   num_value_hidden_channels=256,
                   discrete_value_size=601,
                   network_type_name="alphazero",
                   norm_type="BN",
                   policy_head_type="flat",
                   policy_head_embed_dim=32,
                   block_type="resnet",
                   num_send_pcts=1,
                   pair_action_size=0,
                   pct_head_hidden_dim=64,
                   max_planets=64,
                   max_fleets_per_side=50,
                   use_aux_heads=False,
                   enable_multiselect=False,
                   multiselect_hidden_dim=80,
                   multiselect_mix_components=1,
                   use_wdl_value_head=False,
                   num_value_bins=1,
                   margin_utility_weight=0.0,
                   feature_version=0):

    network = None
    if network_type_name == "alphazero":
        bt = str(block_type).lower()
        if bt in ("entity_transformer", "entity_transformer_fast", "entity_transformer_unified", "entity_transformer_modern", "entity_transformer_swiglu"):
            variant = "bipartite"
            if bt == "entity_transformer_fast":
                variant = "fast"
            elif bt == "entity_transformer_unified":
                variant = "unified"
            elif bt == "entity_transformer_modern":
                variant = "modern"
            elif bt == "entity_transformer_swiglu":
                variant = "swiglu"
            network = GalconEntityTransformerNetwork(
                game_name=game_name,
                num_input_channels=num_input_channels,
                input_channel_height=input_channel_height,
                input_channel_width=input_channel_width,
                num_hidden_channels=num_hidden_channels,
                hidden_channel_height=hidden_channel_height,
                hidden_channel_width=hidden_channel_width,
                num_blocks=num_blocks,
                action_size=action_size,
                num_value_hidden_channels=num_value_hidden_channels,
                discrete_value_size=discrete_value_size,
                max_planets=max_planets,
                max_fleets_per_side=max_fleets_per_side,
                policy_head_embed_dim=policy_head_embed_dim,
                num_send_pcts=num_send_pcts,
                pair_action_size=pair_action_size,
                pct_head_hidden_dim=pct_head_hidden_dim,
                variant=variant,
                use_aux_heads=use_aux_heads,
                enable_multiselect=enable_multiselect,
                multiselect_hidden_dim=multiselect_hidden_dim,
                multiselect_mix_components=multiselect_mix_components,
                use_wdl_value_head=use_wdl_value_head,
                num_value_bins=num_value_bins,
                margin_utility_weight=margin_utility_weight,
                feature_version=feature_version,
            )
        else:
            network = AlphaZeroNetwork(game_name,
                                       num_input_channels,
                                       input_channel_height,
                                       input_channel_width,
                                       num_hidden_channels,
                                       hidden_channel_height,
                                       hidden_channel_width,
                                       num_blocks,
                                       action_size,
                                       num_value_hidden_channels,
                                       discrete_value_size,
                                       norm_type=norm_type,
                                       policy_head_type=policy_head_type,
                                       policy_head_embed_dim=policy_head_embed_dim,
                                       block_type=block_type,
                                       num_send_pcts=num_send_pcts,
                                       pair_action_size=pair_action_size,
                                       pct_head_hidden_dim=pct_head_hidden_dim)
    elif network_type_name == "muzero":
        if "atari" in game_name:
            network = MuZeroAtariNetwork(game_name,
                                         num_input_channels,
                                         input_channel_height,
                                         input_channel_width,
                                         num_hidden_channels,
                                         hidden_channel_height,
                                         hidden_channel_width,
                                         num_action_feature_channels,
                                         num_blocks,
                                         action_size,
                                         num_value_hidden_channels,
                                         discrete_value_size)
        else:
            network = MuZeroNetwork(game_name,
                                    num_input_channels,
                                    input_channel_height,
                                    input_channel_width,
                                    num_hidden_channels,
                                    hidden_channel_height,
                                    hidden_channel_width,
                                    num_action_feature_channels,
                                    num_blocks,
                                    action_size,
                                    num_value_hidden_channels,
                                    discrete_value_size,
                                    norm_type=norm_type,
                                    policy_head_type=policy_head_type,
                                    policy_head_embed_dim=policy_head_embed_dim,
                                    block_type=block_type)
    else:
        assert False

    return network
