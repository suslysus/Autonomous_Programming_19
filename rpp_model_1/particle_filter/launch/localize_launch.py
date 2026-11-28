# MIT License

# Copyright (c) 2020 Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# [파일 역할] 지도 서버와 파티클 필터를 함께 실행하는 위치 추정 진입점.
# 실행 흐름: 지도 YAML 선택 → 지도 서버 활성화 → 설정을 전달해 파티클 필터 실행.
# 이 파일은 실행 구성을 담당하며, 실제 위치 계산은 particle_filter.py에서 수행한다.
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from ament_index_python.packages import get_package_share_directory
import os
import yaml


# 지정한 지도 폴더에서 원본 SLAM 지도(_orig)를 먼저 찾고, 없으면 일반 지도를 찾는다.
# 둘 다 지정되지 않았거나 파일이 없으면 localize.yaml에 적힌 기본 지도 이름을 사용한다.
def resolve_map(map_path, map_name, localize_config):
    """Pick the map yaml the localisation should run against.

    map_path and map_name come down from base_system_launch.xml, so a map switch there
    reaches the particle filter too. Localisation wants the raw SLAM map (<name>_orig)
    where one exists -- the cleaned <name>.png has had features removed that the scan
    match needs. Falls back to the name written in localize.yaml so mapping runs, which
    have no map on disk yet, keep working as before.
    """
    if map_path and map_name:
        for candidate in (map_name + '_orig', map_name):
            path = os.path.join(map_path, candidate + '.yaml')
            if os.path.exists(path):
                return path

    name = yaml.safe_load(open(localize_config))['map_server']['ros__parameters']['map']
    return os.path.join(get_package_share_directory('particle_filter'), 'maps', name + '.yaml')


# LaunchConfiguration 값은 실행 시점에 확정되므로 context에서 문자열로 꺼내 처리한다.
def setup(context, *args, **kwargs):
    get = lambda key: LaunchConfiguration(key).perform(context)
    map_yaml = resolve_map(get('map_path'), get('map_name'), get('localize_config'))
    print(f'[localize_launch] localising against {map_yaml}')

    # lifecycle_manager가 map_server를 자동 활성화하고, 필터는 그 서버에서 지도를 받는다.
    return [
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_localization',
            output='screen',
            parameters=[{'use_sim_time': False},
                        {'autostart': True},
                        {'bond_timeout': 0.0},
                        {'node_names': ['map_server']}]
        ),
        Node(
            package='nav2_map_server',
            executable='map_server',
            name='map_server',
            parameters=[{'yaml_filename': map_yaml},
                        {'topic': 'map'},
                        {'frame_id': 'map'},
                        {'output': 'screen'},
                        {'use_sim_time': False}]
        ),
        Node(
            package='particle_filter',
            executable='particle_filter',
            name='particle_filter',
            parameters=[LaunchConfiguration('localize_config')]
        ),
    ]


# 외부 launch에서 바꿀 수 있는 설정 파일·지도 폴더·지도 이름을 실행 인자로 선언한다.
# OpaqueFunction은 인자 해석이 가능한 실행 시점에 위 setup 함수를 호출한다.
def generate_launch_description():
    localize_config = os.path.join(
        get_package_share_directory('particle_filter'),
        'config',
        'localize.yaml'
    )

    return LaunchDescription([
        DeclareLaunchArgument('localize_config', default_value=localize_config,
                              description='Localization configs'),
        DeclareLaunchArgument('map_path', default_value='',
                              description='Map folder. Empty falls back to localize.yaml'),
        DeclareLaunchArgument('map_name', default_value='',
                              description='Map basename inside map_path'),
        OpaqueFunction(function=setup),
    ])
