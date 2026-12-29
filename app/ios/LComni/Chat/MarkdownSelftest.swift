import SwiftUI

/// Renders one reply that exercises every block the parser handles.
///
/// Only reachable with `-markdown-selftest`. It exists because reply typography is judged by looking
/// at it: block spacing, a quote that spans paragraphs, lists, headings and code all have to look
/// right together, and there is no other way to see that without waiting for a model to write it.
struct MarkdownSelftest: View {
    private static let sample = """
    ## 消失的第十三节车厢

    地铁末班车上，我数了数车厢，只有十二节。但我每天坐的都是十三节编组。

    今天，多出来的那节车厢里坐满了人，他们全都低着头，没有任何表情。

    > 我壮着胆子走进去，发现每个座位上都拿着同一款手机，屏幕上显示着同一个倒计时：00:03:00。
    >
    > 三分钟后，列车到站，他们同时起身，整齐地走向车门。
    >
    > 而我低头看了看自己的手机——屏幕上，也开始了同样的倒计时。

    老周干了七年地铁司机，闭着眼都能摸清这条线的每一个信号灯、每一段弯道。但他从没遇到过今天这种情况。

    有三件事让他困惑：

    - 站台上明明只停了十二节车厢
    - 调度记录里写的是十三节
    - 而时刻表上，这趟车本该在 23:17 发车

    如果你是他，你会：

    1. 先上报调度
    2. 走出驾驶室去看一眼
    3. 当作没看见

    | 编号 | 状态 | 备注 |
    |---|---|---|
    | 12 | 已知 | 末班车 |
    | 13 | **未知** | 多出来的那节 |

    `23:17` 之后的每一分钟，他都在数车厢。
    """

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    BrandMark().frame(width: 18, height: 18)
                    Text("MiniCPM-V 4.7 35B-A3B")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                }
                MarkdownView(text: Self.sample)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
        }
    }
}
