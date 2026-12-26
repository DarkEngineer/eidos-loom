using System.Text;

namespace EidosLoom.Model;

/// <summary>
/// Sudoku tokenizer text mapping (HazyResearch/ncm tokenization/sudoku_tokenizer.py
/// SudokuTokenizer.decode): id 0 -> '_', 1..9 -> '1'..'9', 10 -> '|', 11 -> '<BOS>'.
/// The reference Generator.decode runs with skip_special_tokens=True, which drops
/// the <BOS> id from the text — mirrored by the default here.
/// </summary>
public static class SudokuText
{
    public const int BosTokenId = 11;

    private static readonly string[] Chars =
        ["_", "1", "2", "3", "4", "5", "6", "7", "8", "9", "|", "<BOS>"];

    public static string Decode(ReadOnlySpan<int> ids, bool skipSpecialTokens = true)
    {
        var text = new StringBuilder(ids.Length);
        for (int i = 0; i < ids.Length; i++)
        {
            int id = ids[i];
            if ((uint)id >= (uint)Chars.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(ids), $"id {id} outside [0,{Chars.Length})");
            }

            if (skipSpecialTokens && id == BosTokenId)
            {
                continue;
            }

            text.Append(Chars[id]);
        }

        return text.ToString();
    }
}